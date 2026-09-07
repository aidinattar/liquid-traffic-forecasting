from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LSTMConfig:
    """Hyperparameters of the reference LSTM (Trinh et al., PIMRC 2018, Table I)."""

    input_dim: int
    horizon: int
    hidden_size: int = 64
    num_layers: int = 5
    dense_hidden: int = 64
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 128
    # The paper trains with MAE. That targets the conditional median, which is a
    # mismatch when the model is scored with a squared-error metric on bursty
    # traffic: MAE-trained predictions do not shrink toward the conditional mean.
    loss: str = "mae"
    # The paper's architecture has ~157k weights, which overfits a few thousand
    # traffic windows: without regularization the net memorizes the training
    # deltas and never learns to shrink toward the conditional mean.
    dropout: float = 0.0
    weight_decay: float = 0.0
    early_stopping_patience: int = 0
    seed: int = 7


class _StackedLSTM(nn.Module):
    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            config.input_dim,
            config.hidden_size,
            config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, config.dense_hidden),
            nn.ReLU(),
            nn.Linear(config.dense_hidden, config.horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMForecaster:
    """Stacked LSTM with a feedforward regression head, trained with MAE loss.

    Takes the same windowed inputs as the reservoir models, so the readout and the
    split/scaling/decoding pipeline are shared and the comparison stays honest.
    """

    def __init__(self, config: LSTMConfig, device: str | None = None):
        if config.input_dim <= 0 or config.horizon <= 0:
            raise ValueError("input_dim and horizon must be positive.")
        if config.loss not in ("mae", "mse"):
            raise ValueError(f"Unknown loss={config.loss!r}.")
        self.config = config
        torch.manual_seed(config.seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = _StackedLSTM(config).to(self.device)

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LSTMForecaster":
        cfg = self.config
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(len(y), -1)
        if X.ndim != 3 or X.shape[2] != cfg.input_dim:
            raise ValueError(f"Expected X with shape (n, history, {cfg.input_dim}), got {X.shape}.")

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=cfg.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        loss_fn = nn.L1Loss() if cfg.loss == "mae" else nn.MSELoss()

        early_stopping = cfg.early_stopping_patience > 0 and X_val is not None and y_val is not None
        if early_stopping:
            xv = torch.from_numpy(np.asarray(X_val, dtype=np.float32)).to(self.device)
            yv = torch.from_numpy(np.asarray(y_val, dtype=np.float32).reshape(len(y_val), -1)).to(self.device)
        best_loss, best_state, since_best = float("inf"), None, 0

        for _ in range(cfg.epochs):
            self.net.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss_fn(self.net(xb), yb).backward()
                optimizer.step()
            if not early_stopping:
                continue
            self.net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.net(xv), yv))
            if val_loss < best_loss - 1e-6:
                best_loss, since_best = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                since_best += 1
                if since_best >= cfg.early_stopping_patience:
                    break
        if early_stopping and best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        X = np.asarray(X, dtype=np.float32)
        return self.net(torch.from_numpy(X).to(self.device)).cpu().numpy()