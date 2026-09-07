from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

EsnNonlinearity = str  # "tanh" or "linear"


@dataclass(frozen=True)
class EsnConfig:
    input_dim: int
    reservoir_size: int = 300
    spectral_radius: float = 0.95
    leak_rate: float = 0.3
    input_scale: float = 1.0
    sparsity: float = 0.1
    bias_scale: float = 0.0
    nonlinearity: EsnNonlinearity = "tanh"
    seed: int = 7


class EchoStateNetwork:
    """Fixed leaky-integrator rate reservoir with a trained-elsewhere readout.

    This is the standard non-spiking reservoir. It is here as a control: on the
    synthetic memory tasks a rate reservoir reaches near-perfect linear memory
    capacity, so it separates "reservoir computing is the wrong tool here" from
    "the spiking liquid loses the memory". The recurrent and input weights are
    random and frozen; only the downstream readout is fit.
    """

    def __init__(self, config: EsnConfig):
        if config.nonlinearity not in {"tanh", "linear"}:
            raise ValueError(f"Unknown nonlinearity={config.nonlinearity!r}.")
        if config.input_dim <= 0 or config.reservoir_size <= 0:
            raise ValueError("input_dim and reservoir_size must be positive.")
        if not (0.0 < config.sparsity <= 1.0):
            raise ValueError("sparsity must be in (0, 1].")
        self.config = config
        rng = np.random.default_rng(config.seed)
        n = config.reservoir_size

        self.W_in = rng.normal(0.0, config.input_scale / math.sqrt(config.input_dim), size=(n, config.input_dim))
        self.bias = rng.normal(0.0, config.bias_scale, size=n)
        W = rng.normal(0.0, 1.0, size=(n, n))
        if config.sparsity < 1.0:
            W *= rng.random(W.shape) < config.sparsity
        # Rescale the recurrent matrix to the requested spectral radius: the usual
        # ESN edge-of-chaos knob. Dense eigenvalues are fine at these sizes.
        radius = float(np.max(np.abs(np.linalg.eigvals(W))))
        if radius > 1e-12:
            W *= config.spectral_radius / radius
        self.W = W

    @property
    def state_dim(self) -> int:
        return self.config.reservoir_size

    def run(self, inputs: np.ndarray) -> np.ndarray:
        """Drive the reservoir with a continuous input stream, one row per step."""

        U = np.asarray(inputs, dtype=np.float64)
        if U.ndim != 2 or U.shape[1] != self.config.input_dim:
            raise ValueError(f"Expected inputs with shape (time, {self.config.input_dim}), got {U.shape}.")
        leak = float(self.config.leak_rate)
        linear = self.config.nonlinearity == "linear"
        states = np.zeros((len(U), self.config.reservoir_size), dtype=np.float64)
        x = np.zeros(self.config.reservoir_size, dtype=np.float64)
        for t, u in enumerate(U):
            pre = self.W @ x + self.W_in @ u + self.bias
            x = (1.0 - leak) * x + leak * (pre if linear else np.tanh(pre))
            states[t] = x
        return states