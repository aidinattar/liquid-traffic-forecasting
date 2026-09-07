import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from liquid_traffic.models.esn import EchoStateNetwork, EsnConfig


def test_states_shape_and_finite():
    reservoir = EchoStateNetwork(EsnConfig(input_dim=3, reservoir_size=50, seed=1))
    states = reservoir.run(np.random.default_rng(0).normal(size=(200, 3)))
    assert states.shape == (200, 50)
    assert np.all(np.isfinite(states))


def test_spectral_radius_is_rescaled():
    reservoir = EchoStateNetwork(EsnConfig(input_dim=2, reservoir_size=80, spectral_radius=0.7, seed=2))
    radius = float(np.max(np.abs(np.linalg.eigvals(reservoir.W))))
    assert np.isclose(radius, 0.7, atol=1e-6)


def test_linear_and_tanh_both_run():
    U = np.random.default_rng(3).normal(size=(150, 4))
    for nonlinearity in ("tanh", "linear"):
        states = EchoStateNetwork(EsnConfig(input_dim=4, reservoir_size=40, nonlinearity=nonlinearity, seed=3)).run(U)
        assert np.all(np.isfinite(states))


def test_recovers_recent_input_lags():
    # A rate reservoir should linearly reconstruct recent inputs from its state.
    # This is the linear-memory-capacity property the spiking liquid was missing.
    rng = np.random.default_rng(7)
    u = rng.uniform(-1.0, 1.0, size=(2000, 1))
    states = EchoStateNetwork(
        EsnConfig(input_dim=1, reservoir_size=200, spectral_radius=0.9, leak_rate=1.0, seed=7)
    ).run(u)

    washout, split = 100, 1400

    def lag_r2(k: int) -> float:
        x = states[washout:]
        target = u[washout - k : len(u) - k, 0]
        model = Ridge(alpha=1e-3).fit(x[: split - washout], target[: split - washout])
        pred = model.predict(x[split - washout :])
        return r2_score(target[split - washout :], pred)

    assert lag_r2(1) > 0.9
    assert lag_r2(3) > 0.5