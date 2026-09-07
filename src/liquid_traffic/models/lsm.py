from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import Ridge

LSMStateMode = Literal[
    "trace",
    "counts",
    "trace_counts",
    "trace_membrane",
    "trace_synaptic",
    "trace_membrane_synaptic",
    "trace_counts_membrane",
    "trace_counts_membrane_synaptic",
]
ReservoirArchitecture = Literal["simple", "canonical_ei"]
ConnectivityRule = Literal["random", "distance_1d"]
InputEncoding = Literal["current", "poisson_rate"]
ResetMode = Literal["hard", "soft"]
EIBalance = Literal["none", "global", "row"]


def _safe_effective_rank(states: np.ndarray, max_samples: int = 1000) -> dict[str, float]:
    """Cheap state-space quality diagnostics.

    These are not used for training. They are diagnostics inspired by standard
    reservoir checks: rank, diversity and conditioning of the state matrix.
    """

    X = np.asarray(states, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
        return {
            "state_effective_rank": 0.0,
            "state_participation_ratio": 0.0,
            "state_condition_number": 0.0,
            "state_pairwise_distance_mean": 0.0,
            "state_pairwise_distance_std": 0.0,
        }

    if X.shape[0] > max_samples:
        idx = np.linspace(0, X.shape[0] - 1, max_samples).astype(int)
        X = X[idx]
    X = X - X.mean(axis=0, keepdims=True)
    try:
        singular_values = np.linalg.svd(X, compute_uv=False)
    except np.linalg.LinAlgError:
        return {
            "state_effective_rank": 0.0,
            "state_participation_ratio": 0.0,
            "state_condition_number": 0.0,
            "state_pairwise_distance_mean": 0.0,
            "state_pairwise_distance_std": 0.0,
        }

    singular_values = singular_values[singular_values > 1e-12]
    if len(singular_values) == 0:
        effective_rank = 0.0
        participation = 0.0
        condition = 0.0
    else:
        energy = singular_values**2
        p = energy / max(float(energy.sum()), 1e-12)
        effective_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        participation = float((energy.sum() ** 2) / max(float(np.sum(energy**2)), 1e-12))
        condition = float(singular_values.max() / max(singular_values.min(), 1e-12))

    # Deterministic nearest-neighbor-style sample of pairwise distances.
    n_pairs = min(256, max(0, X.shape[0] - 1))
    if n_pairs > 0:
        left = np.linspace(0, X.shape[0] - 2, n_pairs).astype(int)
        right = left + 1
        dists = np.linalg.norm(X[right] - X[left], axis=1)
        dist_mean = float(dists.mean())
        dist_std = float(dists.std())
    else:
        dist_mean = 0.0
        dist_std = 0.0

    return {
        "state_effective_rank": effective_rank,
        "state_participation_ratio": participation,
        "state_condition_number": condition,
        "state_pairwise_distance_mean": dist_mean,
        "state_pairwise_distance_std": dist_std,
    }


def _branching_summary(spike_matrix: np.ndarray) -> dict[str, float]:
    totals = np.asarray(spike_matrix, dtype=np.float64).sum(axis=1)
    if len(totals) < 2:
        return {
            "branching_factor_mean": 0.0,
            "branching_factor_median": 0.0,
            "branching_factor_fraction_defined": 0.0,
        }
    prev = totals[:-1]
    nxt = totals[1:]
    mask = prev > 0
    if not np.any(mask):
        return {
            "branching_factor_mean": 0.0,
            "branching_factor_median": 0.0,
            "branching_factor_fraction_defined": 0.0,
        }
    ratios = nxt[mask] / prev[mask]
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) == 0:
        return {
            "branching_factor_mean": 0.0,
            "branching_factor_median": 0.0,
            "branching_factor_fraction_defined": 0.0,
        }
    return {
        "branching_factor_mean": float(ratios.mean()),
        "branching_factor_median": float(np.median(ratios)),
        "branching_factor_fraction_defined": float(mask.mean()),
    }


def activity_summary(
    *,
    spike_matrix: np.ndarray,
    states: np.ndarray,
    trace_means: np.ndarray,
    membrane_means: np.ndarray,
    reservoir_size: int,
    reservoir_state_dim: int,
    state_mode: str,
    count_window: int,
    overactive_rate_threshold: float = 0.2,
    history: int | None = None,
    synaptic_means: np.ndarray | None = None,
) -> dict[str, float | int | str]:
    """Summarize spiking activity for one or more liquid reservoirs.

    ``history`` is used for windowed reservoirs where each sample contains
    several simulation steps. With ``history=None``, rows are interpreted as
    single continuous simulation steps.
    """

    n_samples = int(spike_matrix.shape[0])
    sample_span = int(history) if history is not None else 1
    total_simulation_steps = n_samples * sample_span
    total_neuron_steps = total_simulation_steps * int(reservoir_size)

    total_spikes = float(spike_matrix.sum())
    neuron_spike_counts = (
        spike_matrix.sum(axis=0) if n_samples else np.zeros(int(reservoir_size))
    )
    neuron_rates = neuron_spike_counts / max(total_simulation_steps, 1)
    spikes_per_sample = spike_matrix.sum(axis=1) if n_samples else np.zeros(0)
    spikes_per_step = spikes_per_sample / max(sample_span, 1)
    state_norms = np.linalg.norm(states, axis=1) if len(states) else np.zeros(0)

    out: dict[str, float | int | str] = {
        "n_samples": n_samples,
        "reservoir_size": int(reservoir_size),
        "reservoir_state_dim": int(reservoir_state_dim),
        "state_mode": state_mode,
        "count_window": int(count_window),
        "total_simulation_steps": int(total_simulation_steps),
        "total_neuron_steps": int(total_neuron_steps),
        "total_spikes": total_spikes,
        "mean_spike_rate_per_neuron_step": float(total_spikes / max(total_neuron_steps, 1)),
        "mean_spikes_per_step": float(spikes_per_step.mean()) if n_samples else 0.0,
        "std_spikes_per_step": float(spikes_per_step.std()) if n_samples else 0.0,
        "min_spikes_per_step": float(spikes_per_step.min()) if n_samples else 0.0,
        "max_spikes_per_step": float(spikes_per_step.max()) if n_samples else 0.0,
        "fraction_silent_neurons": float(np.mean(neuron_spike_counts == 0.0)),
        "fraction_active_neurons": float(np.mean(neuron_spike_counts > 0.0)),
        "fraction_overactive_neurons": float(
            np.mean(neuron_rates > overactive_rate_threshold)
        ),
        "mean_neuron_spike_rate": float(neuron_rates.mean()),
        "std_neuron_spike_rate": float(neuron_rates.std()),
        "max_neuron_spike_rate": float(neuron_rates.max()) if len(neuron_rates) else 0.0,
        "mean_state_norm": float(state_norms.mean()) if len(state_norms) else 0.0,
        "std_state_norm": float(state_norms.std()) if len(state_norms) else 0.0,
        "mean_trace_value": float(np.mean(trace_means)) if len(trace_means) else 0.0,
        "mean_final_membrane_value": float(np.mean(membrane_means)) if len(membrane_means) else 0.0,
        "mean_synaptic_current_value": float(np.mean(synaptic_means)) if synaptic_means is not None and len(synaptic_means) else 0.0,
    }
    out.update(_branching_summary(spike_matrix if history is None else spikes_per_step[:, None]))
    out.update(_safe_effective_rank(states))
    if history is not None:
        out["history"] = int(history)
        out["mean_spikes_per_window"] = float(spikes_per_sample.mean()) if n_samples else 0.0
        out["std_spikes_per_window"] = float(spikes_per_sample.std()) if n_samples else 0.0
        out["min_spikes_per_window"] = float(spikes_per_sample.min()) if n_samples else 0.0
        out["max_spikes_per_window"] = float(spikes_per_sample.max()) if n_samples else 0.0
    return out


@dataclass(frozen=True)
class LSMConfig:
    input_dim: int
    reservoir_size: int = 300
    connectivity: float = 0.1
    input_scale: float = 0.6
    recurrent_scale: float = 0.8
    tau_mem: float = 20.0
    tau_trace: float = 30.0
    threshold: float = 1.0
    reset_value: float = 0.0
    dt: float = 1.0
    seed: int = 7
    state_mode: LSMStateMode = "trace"
    count_window: int = 30
    use_membrane_in_state: bool = False
    overactive_rate_threshold: float = 0.2
    reservoir_architecture: ReservoirArchitecture = "simple"
    connectivity_rule: ConnectivityRule = "random"
    distance_length_scale: float = 0.15
    tau_syn: float = 5.0
    refractory_steps: int = 0
    excitatory_fraction: float = 0.8
    excitatory_scale: float = 1.0
    inhibitory_scale: float = 1.0
    # With 80/20 E/I and symmetric magnitudes the inhibition cannot cancel the excitation,
    # leaving a positive common mode: the mean row sum feeds back through the membrane with
    # gain 1/(1 - mem_decay), so the network latches on as soon as the input makes it fire
    # and the membrane is fast enough to express it. 'global' rescales all inhibitory columns
    # by one gain, which zeroes the mean row sum but not its spread; 'row' gives every
    # postsynaptic neuron its own gain, so each row cancels individually. Both restore the
    # spectral radius afterwards and leave topology, Dale's law and the relative weights alone.
    ei_balance: EIBalance = "none"
    input_sparsity: float = 1.0
    input_encoding: InputEncoding = "current"
    input_poisson_max_rate: float = 0.2
    input_poisson_gain: float = 1.0
    # Enhancements to lift memory capacity toward a rate reservoir. Defaults keep
    # the original homogeneous, hard-reset behavior. ``reset_mode='soft'`` subtracts
    # the threshold on a spike instead of clamping to reset_value, so the membrane
    # keeps graded subthreshold information for analog readout. The two spreads add
    # per-neuron lognormal heterogeneity to tau_mem and threshold, which breaks the
    # global-synchrony / low-rank regime.
    reset_mode: ResetMode = "hard"
    tau_mem_spread: float = 0.0
    threshold_spread: float = 0.0
    # A membrane driven by a constant current I settles at I / (1 - mem_decay), so changing
    # tau_mem also changes the drive against a fixed threshold: the gain runs from 20.5 at
    # tau_mem=20 to 1.58 at tau_mem=1. Scaling the current that enters the membrane by
    # (1 - mem_decay) / (1 - reference_decay) holds that steady-state amplitude fixed, which
    # makes tau_mem comparable across a sweep. It applies to the recurrent current as well as
    # the input, and multiplies the current at each step rather than the stored matrices, so
    # paired runs keep bit-identical W_in and W_rec.
    current_gain: float = 1.0


@dataclass(frozen=True)
class LSMSequenceState:
    states: np.ndarray
    spikes: np.ndarray
    trace_means: np.ndarray
    membrane_means: np.ndarray
    synaptic_means: np.ndarray


class LSMReservoir:
    """Fixed random LIF liquid.

    ``reservoir_architecture='simple'`` preserves the original lightweight model.
    ``reservoir_architecture='canonical_ei'`` adds canonical LSM ingredients:
    Dale-style E/I recurrent signs, exponential synaptic currents, optional
    refractory dynamics, structured connectivity, and explicit input encoding.
    """

    VALID_STATE_MODES = {
        "trace",
        "counts",
        "trace_counts",
        "trace_membrane",
        "trace_synaptic",
        "trace_membrane_synaptic",
        "trace_counts_membrane",
        "trace_counts_membrane_synaptic",
    }
    VALID_ARCHITECTURES = {"simple", "canonical_ei"}
    VALID_CONNECTIVITY_RULES = {"random", "distance_1d"}
    VALID_INPUT_ENCODINGS = {"current", "poisson_rate"}

    def __init__(self, config: LSMConfig):
        if config.state_mode not in self.VALID_STATE_MODES:
            raise ValueError(f"Unknown state_mode={config.state_mode!r}.")
        if config.reservoir_architecture not in self.VALID_ARCHITECTURES:
            raise ValueError(f"Unknown reservoir_architecture={config.reservoir_architecture!r}.")
        if config.connectivity_rule not in self.VALID_CONNECTIVITY_RULES:
            raise ValueError(f"Unknown connectivity_rule={config.connectivity_rule!r}.")
        if config.input_encoding not in self.VALID_INPUT_ENCODINGS:
            raise ValueError(f"Unknown input_encoding={config.input_encoding!r}.")
        if config.count_window <= 0:
            raise ValueError("count_window must be positive.")
        if config.tau_mem <= 0 or config.tau_trace <= 0 or config.tau_syn <= 0:
            raise ValueError("tau_mem, tau_trace and tau_syn must be positive.")
        if config.current_gain <= 0:
            raise ValueError("current_gain must be positive.")
        if config.ei_balance not in ("none", "global", "row"):
            raise ValueError(f"Unknown ei_balance={config.ei_balance!r}.")
        if not (0.0 <= config.connectivity <= 1.0):
            raise ValueError("connectivity must be in [0, 1].")
        if not (0.0 < config.excitatory_fraction < 1.0):
            raise ValueError("excitatory_fraction must be in (0, 1).")
        if config.excitatory_scale < 0 or config.inhibitory_scale < 0:
            raise ValueError("excitatory_scale and inhibitory_scale must be non-negative.")
        if not (0.0 < config.input_sparsity <= 1.0):
            raise ValueError("input_sparsity must be in (0, 1].")
        if config.refractory_steps < 0:
            raise ValueError("refractory_steps must be non-negative.")
        if config.distance_length_scale <= 0:
            raise ValueError("distance_length_scale must be positive.")
        if not (0.0 <= config.input_poisson_max_rate <= 1.0):
            raise ValueError("input_poisson_max_rate must be in [0, 1].")
        if config.input_poisson_gain <= 0:
            raise ValueError("input_poisson_gain must be positive.")
        if config.reset_mode not in ("hard", "soft"):
            raise ValueError(f"Unknown reset_mode={config.reset_mode!r}.")
        if config.tau_mem_spread < 0 or config.threshold_spread < 0:
            raise ValueError("tau_mem_spread and threshold_spread must be non-negative.")

        self.config = config
        self.state_mode: LSMStateMode = config.state_mode
        if config.use_membrane_in_state and config.state_mode == "trace":
            self.state_mode = "trace_membrane"

        self.rng = np.random.default_rng(config.seed)
        self.sim_rng = np.random.default_rng(config.seed + 7919)
        self.excitatory_mask = self._init_excitatory_mask()
        self.W_in = self._init_input_weights()
        self.W_rec = self._init_recurrent_weights()

        # Per-neuron heterogeneity is drawn after the weights so homogeneous runs
        # keep their exact RNG stream (and scalar decay/threshold) as before.
        if config.tau_mem_spread > 0.0:
            tau_mem = float(config.tau_mem) * self.rng.lognormal(0.0, config.tau_mem_spread, config.reservoir_size)
            self.mem_decay = np.exp(-config.dt / tau_mem)
        else:
            self.mem_decay = float(np.exp(-config.dt / config.tau_mem))
        if config.threshold_spread > 0.0:
            self.threshold = float(config.threshold) * self.rng.lognormal(0.0, config.threshold_spread, config.reservoir_size)
        else:
            self.threshold = float(config.threshold)
        self.trace_decay = float(np.exp(-config.dt / config.tau_trace))
        self.syn_decay = float(np.exp(-config.dt / config.tau_syn))

    def _init_excitatory_mask(self) -> np.ndarray:
        cfg = self.config
        if cfg.reservoir_architecture != "canonical_ei":
            return np.ones(cfg.reservoir_size, dtype=bool)
        n_exc = int(round(cfg.reservoir_size * cfg.excitatory_fraction))
        n_exc = min(max(n_exc, 1), cfg.reservoir_size - 1)
        mask = np.zeros(cfg.reservoir_size, dtype=bool)
        mask[:n_exc] = True
        self.rng.shuffle(mask)
        return mask

    @property
    def n_excitatory(self) -> int:
        return int(np.sum(self.excitatory_mask))

    @property
    def n_inhibitory(self) -> int:
        return int(self.config.reservoir_size - self.n_excitatory)

    def _init_input_weights(self) -> np.ndarray:
        cfg = self.config
        weights = self.rng.normal(
            loc=0.0,
            scale=cfg.input_scale / np.sqrt(max(cfg.input_dim, 1)),
            size=(cfg.reservoir_size, cfg.input_dim),
        )
        if cfg.input_sparsity < 1.0:
            mask = self.rng.random(weights.shape) < cfg.input_sparsity
            weights = weights * mask
        return weights

    def _connectivity_mask(self) -> np.ndarray:
        cfg = self.config
        n = cfg.reservoir_size
        if cfg.connectivity_rule == "random":
            mask = self.rng.random((n, n)) < cfg.connectivity
            np.fill_diagonal(mask, False)
            return mask

        # Distance-dependent 1D ring. The probabilities are normalized so the
        # expected density remains close to ``connectivity``.
        positions = np.arange(n)
        dist = np.abs(positions[:, None] - positions[None, :])
        dist = np.minimum(dist, n - dist) / max(n, 1)
        raw = np.exp(-dist / cfg.distance_length_scale)
        np.fill_diagonal(raw, 0.0)
        mean_raw = float(raw.mean()) if raw.size else 1.0
        prob = np.clip(raw / max(mean_raw, 1e-12) * cfg.connectivity, 0.0, 1.0)
        mask = self.rng.random((n, n)) < prob
        np.fill_diagonal(mask, False)
        return mask

    def _init_recurrent_weights(self) -> np.ndarray:
        cfg = self.config
        if cfg.reservoir_architecture == "canonical_ei":
            return self._init_recurrent_weights_canonical_ei()
        return self._init_recurrent_weights_simple()

    def _init_recurrent_weights_simple(self) -> np.ndarray:
        cfg = self.config
        mask = self._connectivity_mask()
        weights = self.rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(max(cfg.reservoir_size * cfg.connectivity, 1.0)),
            size=(cfg.reservoir_size, cfg.reservoir_size),
        )
        W = weights * mask
        return self._scale_recurrent_matrix(W)

    def _init_recurrent_weights_canonical_ei(self) -> np.ndarray:
        cfg = self.config
        n = cfg.reservoir_size
        mask = self._connectivity_mask()
        fan_in = max(n * cfg.connectivity, 1.0)
        magnitudes = self.rng.lognormal(mean=-0.5, sigma=0.5, size=(n, n)) / np.sqrt(fan_in)
        presynaptic_sign = np.where(
            self.excitatory_mask,
            cfg.excitatory_scale,
            -cfg.inhibitory_scale,
        )
        exc = self.excitatory_mask
        if cfg.ei_balance == "row":
            mask = self._ensure_ei_fan_in(mask, exc)
        W = magnitudes * presynaptic_sign[None, :] * mask

        e_row = W[:, exc].sum(axis=1)
        i_row = W[:, ~exc].sum(axis=1)
        self.rows_without_excitation_ = float(np.mean(np.abs(e_row) < 1e-12))
        self.rows_without_inhibition_ = float(np.mean(np.abs(i_row) < 1e-12))
        self.inhibitory_gain_ = 1.0
        self.row_gain_quantiles_ = (1.0, 1.0, 1.0, 1.0)

        if cfg.ei_balance == "global":
            # One gain for the whole matrix: the mean row sum goes to zero, its spread does not.
            e_contrib, i_contrib = float(e_row.mean()), float(i_row.mean())
            if abs(i_contrib) > 1e-12:
                self.inhibitory_gain_ = abs(e_contrib) / abs(i_contrib)
                W[:, ~exc] *= self.inhibitory_gain_
        elif cfg.ei_balance == "row":
            # Every postsynaptic neuron gets its own gain, so each row sums to zero and the common
            # mode disappears row by row rather than only on average. _ensure_ei_fan_in guarantees
            # every row has something to balance; the guard is kept for degenerate configurations.
            gains = np.ones_like(e_row)
            usable = np.abs(i_row) > 1e-12
            gains[usable] = np.abs(e_row[usable]) / np.abs(i_row[usable])
            self.inhibitory_gain_ = float(gains[usable].mean()) if usable.any() else 1.0
            self.row_gain_quantiles_ = tuple(
                float(v) for v in np.quantile(gains, [0.0, 0.5, 0.95, 1.0])
            )
            W[:, ~exc] *= gains[:, None]
        return self._scale_recurrent_matrix(W)

    def _ensure_ei_fan_in(self, mask: np.ndarray, exc: np.ndarray) -> np.ndarray:
        """Give every postsynaptic neuron at least one excitatory and one inhibitory input.

        Row balancing has nothing to cancel on a row that drew no inhibition, and zeroing such a
        row would silently change the topology. Instead the missing connection is added, drawn
        from the population it lacks. At 10% connectivity and 60 inhibitory neurons a handful of
        rows per matrix need it.
        """

        mask = mask.copy()
        e_ids, i_ids = np.flatnonzero(exc), np.flatnonzero(~exc)
        self.rows_repaired_ = 0
        for ids in (e_ids, i_ids):
            if len(ids) == 0:
                continue
            missing = np.flatnonzero(~mask[:, ids].any(axis=1))
            for row in missing:
                choices = ids[ids != row]  # no self-connection
                if len(choices):
                    mask[row, self.rng.choice(choices)] = True
                    self.rows_repaired_ += 1
        return mask

    def _scale_recurrent_matrix(self, W: np.ndarray) -> np.ndarray:
        cfg = self.config
        self.actual_connectivity_ = float(np.count_nonzero(W) / max(W.size - cfg.reservoir_size, 1))
        try:
            eigvals = np.linalg.eigvals(W)
            radius = float(np.max(np.abs(eigvals)))
        except np.linalg.LinAlgError:
            radius = 0.0
        self.raw_spectral_radius_ = radius
        if radius > 1e-12:
            W = W / radius * cfg.recurrent_scale
            self.scaled_spectral_radius_ = float(cfg.recurrent_scale)
        else:
            W = W * cfg.recurrent_scale
            self.scaled_spectral_radius_ = 0.0
        return W

    @property
    def state_components(self) -> tuple[str, ...]:
        if self.state_mode == "trace":
            return ("trace",)
        if self.state_mode == "counts":
            return ("counts",)
        if self.state_mode == "trace_counts":
            return ("trace", "counts")
        if self.state_mode == "trace_membrane":
            return ("trace", "membrane")
        if self.state_mode == "trace_synaptic":
            return ("trace", "synaptic")
        if self.state_mode == "trace_membrane_synaptic":
            return ("trace", "membrane", "synaptic")
        if self.state_mode == "trace_counts_membrane":
            return ("trace", "counts", "membrane")
        if self.state_mode == "trace_counts_membrane_synaptic":
            return ("trace", "counts", "membrane", "synaptic")
        raise ValueError(f"Unknown state_mode={self.state_mode!r}.")

    @property
    def state_dim(self) -> int:
        return self.config.reservoir_size * len(self.state_components)

    def _state_from_components(
        self,
        *,
        trace: np.ndarray,
        counts: np.ndarray,
        membrane: np.ndarray,
        synaptic: np.ndarray,
    ) -> np.ndarray:
        values = []
        for component in self.state_components:
            if component == "trace":
                values.append(trace)
            elif component == "counts":
                values.append(counts)
            elif component == "membrane":
                values.append(membrane)
            elif component == "synaptic":
                values.append(synaptic)
            else:
                raise ValueError(f"Unknown state component={component!r}.")
        if len(values) == 1:
            return values[0].copy()
        return np.concatenate(values, axis=0)

    def _activity_summary(
        self,
        *,
        spike_matrix: np.ndarray,
        states: np.ndarray,
        trace_means: np.ndarray,
        membrane_means: np.ndarray,
        synaptic_means: np.ndarray | None = None,
        history: int | None = None,
    ) -> dict[str, float | int | str]:
        cfg = self.config
        out = activity_summary(
            spike_matrix=spike_matrix,
            states=states,
            trace_means=trace_means,
            membrane_means=membrane_means,
            synaptic_means=synaptic_means if synaptic_means is not None else np.zeros_like(trace_means),
            reservoir_size=cfg.reservoir_size,
            reservoir_state_dim=self.state_dim,
            state_mode=self.state_mode,
            count_window=cfg.count_window,
            overactive_rate_threshold=cfg.overactive_rate_threshold,
            history=history,
        )
        out["reservoir_architecture"] = cfg.reservoir_architecture
        out["connectivity_rule"] = cfg.connectivity_rule
        out["distance_length_scale"] = float(cfg.distance_length_scale)
        out["actual_connectivity"] = float(getattr(self, "actual_connectivity_", 0.0))
        out["raw_spectral_radius"] = float(getattr(self, "raw_spectral_radius_", 0.0))
        out["scaled_spectral_radius"] = float(getattr(self, "scaled_spectral_radius_", 0.0))
        out["tau_syn"] = float(cfg.tau_syn)
        out["refractory_steps"] = int(cfg.refractory_steps)
        out["excitatory_fraction"] = float(cfg.excitatory_fraction)
        out["excitatory_scale"] = float(cfg.excitatory_scale)
        out["inhibitory_scale"] = float(cfg.inhibitory_scale)
        out["n_excitatory"] = int(self.n_excitatory)
        out["n_inhibitory"] = int(self.n_inhibitory)
        out["input_sparsity"] = float(cfg.input_sparsity)
        out["input_encoding"] = cfg.input_encoding
        out["input_poisson_max_rate"] = float(cfg.input_poisson_max_rate)
        out["input_poisson_gain"] = float(cfg.input_poisson_gain)
        return out

    def _encode_input(self, x_t: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg.input_encoding == "current":
            return x_t
        # Stochastic rate code for input streams. This is disabled by default.
        prob = cfg.input_poisson_max_rate / (1.0 + np.exp(-cfg.input_poisson_gain * x_t))
        return self.sim_rng.binomial(1, prob).astype(np.float64)

    def _apply_reset(self, v: np.ndarray, new_spikes: np.ndarray) -> np.ndarray:
        # Hard reset clamps spiking neurons to reset_value (original behavior).
        # Soft reset subtracts the threshold, keeping the graded overshoot so the
        # membrane readout stays informative under high firing rates.
        if self.config.reset_mode == "soft":
            return np.where(new_spikes > 0, v - self.threshold, v)
        return np.where(new_spikes > 0, self.config.reset_value, v)

    def _step_simple(
        self,
        x_t: np.ndarray,
        *,
        v: np.ndarray,
        spikes: np.ndarray,
        syn_current: np.ndarray,
        refractory: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        encoded = self._encode_input(x_t)
        current = self.W_in @ encoded + self.W_rec @ spikes
        v = self.mem_decay * v + cfg.current_gain * current
        new_spikes = (v >= self.threshold).astype(np.float64)
        v = self._apply_reset(v, new_spikes)
        syn_current = self.W_rec @ spikes
        return v, new_spikes, syn_current, refractory

    def _step_canonical_ei(
        self,
        x_t: np.ndarray,
        *,
        v: np.ndarray,
        spikes: np.ndarray,
        syn_current: np.ndarray,
        refractory: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        encoded = self._encode_input(x_t)
        syn_current = self.syn_decay * syn_current + self.W_rec @ spikes
        input_current = self.W_in @ encoded
        active = refractory <= 0

        v_candidate = self.mem_decay * v + cfg.current_gain * (input_current + syn_current)
        v = np.where(active, v_candidate, cfg.reset_value)
        new_spikes = ((v >= self.threshold) & active).astype(np.float64)
        v = self._apply_reset(v, new_spikes)

        refractory = np.maximum(refractory - 1, 0)
        if cfg.refractory_steps > 0:
            refractory = np.where(new_spikes > 0, cfg.refractory_steps, refractory)
        return v, new_spikes, syn_current, refractory

    def _run_step(
        self,
        x_t: np.ndarray,
        *,
        v: np.ndarray,
        spikes: np.ndarray,
        syn_current: np.ndarray,
        refractory: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.config.reservoir_architecture == "canonical_ei":
            return self._step_canonical_ei(
                x_t,
                v=v,
                spikes=spikes,
                syn_current=syn_current,
                refractory=refractory,
            )
        return self._step_simple(
            x_t,
            v=v,
            spikes=spikes,
            syn_current=syn_current,
            refractory=refractory,
        )

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, float | int | str]]:
        """Map input windows to final reservoir states."""

        if X.ndim != 3:
            raise ValueError(f"Expected X with shape (n, history, input_dim), got {X.shape}.")
        if X.shape[2] != self.config.input_dim:
            raise ValueError(f"Expected input_dim={self.config.input_dim}, got {X.shape[2]}.")

        n_samples, history, _ = X.shape
        cfg = self.config
        states = np.empty((n_samples, self.state_dim), dtype=np.float64)
        spike_matrix = np.zeros((n_samples, cfg.reservoir_size), dtype=np.float64)
        trace_means = np.zeros(n_samples, dtype=np.float64)
        final_membrane_means = np.zeros(n_samples, dtype=np.float64)
        synaptic_means = np.zeros(n_samples, dtype=np.float64)

        count_window = min(cfg.count_window, history)
        for i in range(n_samples):
            v = np.zeros(cfg.reservoir_size, dtype=np.float64)
            spikes = np.zeros(cfg.reservoir_size, dtype=np.float64)
            syn_current = np.zeros(cfg.reservoir_size, dtype=np.float64)
            refractory = np.zeros(cfg.reservoir_size, dtype=np.int64)
            trace = np.zeros(cfg.reservoir_size, dtype=np.float64)
            window_spikes = np.zeros(cfg.reservoir_size, dtype=np.float64)
            rolling_counts = np.zeros(cfg.reservoir_size, dtype=np.float64)
            count_buffer = np.zeros((count_window, cfg.reservoir_size), dtype=np.float64)

            for t in range(history):
                v, spikes, syn_current, refractory = self._run_step(
                    X[i, t],
                    v=v,
                    spikes=spikes,
                    syn_current=syn_current,
                    refractory=refractory,
                )
                trace = self.trace_decay * trace + spikes
                window_spikes += spikes

                pos = t % count_window
                rolling_counts -= count_buffer[pos]
                count_buffer[pos] = spikes
                rolling_counts += spikes

            states[i] = self._state_from_components(
                trace=trace,
                counts=rolling_counts,
                membrane=v,
                synaptic=syn_current,
            )
            spike_matrix[i] = window_spikes
            trace_means[i] = float(np.mean(trace))
            final_membrane_means[i] = float(np.mean(v))
            synaptic_means[i] = float(np.mean(syn_current))

        diagnostics = self._activity_summary(
            spike_matrix=spike_matrix,
            states=states,
            trace_means=trace_means,
            membrane_means=final_membrane_means,
            synaptic_means=synaptic_means,
            history=history,
        )
        return states, diagnostics

    def run_sequence(self, X: np.ndarray) -> LSMSequenceState:
        """Run the liquid continuously over one feature sequence."""

        if X.ndim != 2:
            raise ValueError(f"Expected X with shape (time, input_dim), got {X.shape}.")
        if X.shape[1] != self.config.input_dim:
            raise ValueError(f"Expected input_dim={self.config.input_dim}, got {X.shape[1]}.")

        cfg = self.config
        n_steps = X.shape[0]
        states = np.empty((n_steps, self.state_dim), dtype=np.float64)
        spike_matrix = np.empty((n_steps, cfg.reservoir_size), dtype=np.float64)
        trace_means = np.empty(n_steps, dtype=np.float64)
        membrane_means = np.empty(n_steps, dtype=np.float64)
        synaptic_means = np.empty(n_steps, dtype=np.float64)

        v = np.zeros(cfg.reservoir_size, dtype=np.float64)
        spikes = np.zeros(cfg.reservoir_size, dtype=np.float64)
        syn_current = np.zeros(cfg.reservoir_size, dtype=np.float64)
        refractory = np.zeros(cfg.reservoir_size, dtype=np.int64)
        trace = np.zeros(cfg.reservoir_size, dtype=np.float64)
        rolling_counts = np.zeros(cfg.reservoir_size, dtype=np.float64)
        count_buffer = np.zeros((cfg.count_window, cfg.reservoir_size), dtype=np.float64)

        for t in range(n_steps):
            v, spikes, syn_current, refractory = self._run_step(
                X[t],
                v=v,
                spikes=spikes,
                syn_current=syn_current,
                refractory=refractory,
            )
            trace = self.trace_decay * trace + spikes

            pos = t % cfg.count_window
            rolling_counts -= count_buffer[pos]
            count_buffer[pos] = spikes
            rolling_counts += spikes

            states[t] = self._state_from_components(
                trace=trace,
                counts=rolling_counts,
                membrane=v,
                synaptic=syn_current,
            )
            spike_matrix[t] = spikes
            trace_means[t] = float(np.mean(trace))
            membrane_means[t] = float(np.mean(v))
            synaptic_means[t] = float(np.mean(syn_current))

        return LSMSequenceState(
            states=states,
            spikes=spike_matrix,
            trace_means=trace_means,
            membrane_means=membrane_means,
            synaptic_means=synaptic_means,
        )

    def summarize_sequence(
        self,
        sequence: LSMSequenceState,
        indices: np.ndarray | None = None,
    ) -> dict[str, float | int | str]:
        """Summarize continuous liquid activity over selected time indices."""

        if indices is None:
            idx = np.arange(sequence.states.shape[0])
        else:
            idx = np.asarray(indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < sequence.states.shape[0])]

        return self._activity_summary(
            spike_matrix=sequence.spikes[idx],
            states=sequence.states[idx],
            trace_means=sequence.trace_means[idx],
            membrane_means=sequence.membrane_means[idx],
            synaptic_means=sequence.synaptic_means[idx],
            history=None,
        )

    def transform_sequence(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, float | int | str]]:
        sequence = self.run_sequence(X)
        return sequence.states, self.summarize_sequence(sequence)


class LSMReadoutRegressor:
    """Fixed LIF reservoir with ridge readout."""

    def __init__(self, reservoir: LSMReservoir, ridge_alpha: float = 1.0):
        self.reservoir = reservoir
        self.ridge_alpha = ridge_alpha
        self.readout = Ridge(alpha=ridge_alpha)
        self.train_diagnostics_: dict[str, float | int | str] = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LSMReadoutRegressor:
        states, diagnostics = self.reservoir.transform(X)
        self.readout.fit(states, y, sample_weight=sample_weight)
        self.train_diagnostics_ = diagnostics
        return self

    def fit_states(
        self,
        states: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LSMReadoutRegressor:
        self.readout.fit(states, y, sample_weight=sample_weight)
        self.train_diagnostics_ = {}
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, float | int | str]]:
        states, diagnostics = self.reservoir.transform(X)
        return self.readout.predict(states), diagnostics

    def predict_states(self, states: np.ndarray) -> np.ndarray:
        return self.readout.predict(states)
