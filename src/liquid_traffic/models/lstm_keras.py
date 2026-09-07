"""Keras reconstruction of the PIMRC-2018 LSTM, kept separate from the torch model in lstm.py.

Five stacked LSTM layers of 64 units, one feedforward hidden layer, Adam at 1e-3, MAE loss, 100 fixed
epochs, and none of the regularisation the paper does not mention. Three candidates fixed in advance
cover the two ambiguities the text leaves open, the target dimensionality and the feedforward
activation:

    A  scalar downlink target, ReLU hidden layer   (softmax read as loose wording)
    B  full S(T+h) vector target, ReLU hidden layer
    C  scalar target, softmax hidden layer         (literal reading; a length-1 softmax output would
                                                    be degenerate and is excluded)

Where each choice comes from is recorded in reports/pimrc2018_lstm_replication_contract.md.
TensorFlow is imported lazily so the module loads without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class PimrcLSTMConfig:
    """PIMRC 2018 paper-protocol reconstruction. Provenance of every field is in the contract."""

    input_dim: int                       # |S(T)|; 7 with our reconstructed S(T)   [DOCUMENTED: multivariate]
    timesteps: int = 10                  # K past observations                     [DOCUMENTED: K=10]
    n_lstm_layers: int = 5               # Table I                                 [DOCUMENTED]
    units: int = 64                      # Table I: LSTM Hidden States             [DOCUMENTED]
    ff_hidden_layers: int = 1            # Table I: Feedforward Hidden Layers = 1  [DOCUMENTED count]
    ff_hidden_units: int = 64            # width                                   [ARBITRARY RECONSTRUCTION CHOICE: not specified]
    ff_activation: str = "relu"          # A/B relu, C softmax                     [AMBIGUOUS: softmax reading]
    output_dim: int = 1                  # A/C scalar, B |S(T)|                    [AMBIGUOUS: target dim]
    output_activation: str = "linear"    # regression output                      [INFERRED: MAE + continuous target]
    learning_rate: float = 1e-3          # Table I                                 [DOCUMENTED]
    epochs: int = 100                    # Table I; paper-protocol => no early stop [DOCUMENTED]
    loss: str = "mae"                    # Table I                                 [DOCUMENTED]
    batch_size: int = 128                #                                         [ARBITRARY RECONSTRUCTION CHOICE: not specified]
    shuffle: bool = True                 #                                         [ARBITRARY RECONSTRUCTION CHOICE: not specified]
    dropout: float = 0.0                 # none documented                         [INFERRED: paper silent -> 0]
    recurrent_dropout: float = 0.0       #                                         [INFERRED: paper silent -> 0]
    seed: int | None = None
    notes: List[str] = field(default_factory=lambda: [
        "Keras LSTM/Dense init defaults (glorot kernel, orthogonal recurrent, unit_forget_bias=True, "
        "zeros bias) are INFERRED to match the 2018-era Keras; exact TF/Keras version NOT determinable.",
        "stateless (state reset per sequence) — NOT SPECIFIED by the paper.",
    ])


def build_model(cfg: PimrcLSTMConfig):
    """Build the Keras Sequential model for a candidate. Imports TensorFlow lazily."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    tf.keras.backend.clear_session()   # avoid graph/state accumulation across many fits
    if cfg.seed is not None:
        tf.keras.utils.set_random_seed(cfg.seed)   # applies to Keras weight init + shuffling
    if cfg.ff_hidden_layers != 1:
        raise ValueError("The paper fixes exactly 1 feedforward hidden layer.")

    net = models.Sequential(name="pimrc2018_lstm")
    net.add(layers.Input(shape=(cfg.timesteps, cfg.input_dim)))
    for i in range(cfg.n_lstm_layers):
        # many-to-one stacked LSTM: intermediate layers return sequences, the last returns only h_T
        net.add(layers.LSTM(cfg.units, return_sequences=(i < cfg.n_lstm_layers - 1),
                            dropout=cfg.dropout, recurrent_dropout=cfg.recurrent_dropout,
                            name=f"lstm_{i + 1}"))
    net.add(layers.Dense(cfg.ff_hidden_units, activation=cfg.ff_activation, name="ff_hidden"))
    net.add(layers.Dense(cfg.output_dim, activation=cfg.output_activation, name="output"))
    net.compile(optimizer=optimizers.Adam(learning_rate=cfg.learning_rate), loss=cfg.loss)
    return net


# --- the three a-priori candidates (input_dim to be set to |S(T)|, e.g. 7) ---
def candidate(name: str, input_dim: int, seed: int | None = None) -> PimrcLSTMConfig:
    if name == "A":   # scalar DL, ReLU FF, linear out
        return PimrcLSTMConfig(input_dim=input_dim, output_dim=1, ff_activation="relu", seed=seed)
    if name == "B":   # vector S(T+h), ReLU FF, linear out
        return PimrcLSTMConfig(input_dim=input_dim, output_dim=input_dim, ff_activation="relu", seed=seed)
    if name == "C":   # scalar DL, SOFTMAX FF hidden, linear out
        return PimrcLSTMConfig(input_dim=input_dim, output_dim=1, ff_activation="softmax", seed=seed)
    raise ValueError(f"unknown candidate {name!r} (A, B, C)")


def keras_param_count(cfg: PimrcLSTMConfig) -> dict:
    """Exact Keras parameter counts (no TF needed). Keras LSTM has ONE bias of 4*units:
    params = 4*units*(input + units + 1). Dense: out*(in+1)."""
    layers_ = []
    prev = cfg.input_dim
    for i in range(cfg.n_lstm_layers):
        p = 4 * cfg.units * (prev + cfg.units + 1)
        layers_.append((f"lstm_{i+1}", p)); prev = cfg.units
    layers_.append(("ff_hidden", cfg.ff_hidden_units * (prev + 1))); prev = cfg.ff_hidden_units
    layers_.append(("output", cfg.output_dim * (prev + 1)))
    total = sum(p for _, p in layers_)
    return {"per_layer": layers_, "total": total}


if __name__ == "__main__":  # analytic summary without TensorFlow
    for name in ("A", "B", "C"):
        cfg = candidate(name, input_dim=7)
        pc = keras_param_count(cfg)
        print(f"candidate {name}: output_dim={cfg.output_dim} ff_activation={cfg.ff_activation} "
              f"-> total params {pc['total']:,}")
        for lname, p in pc["per_layer"]:
            print(f"    {lname:10} {p:>8,}")
