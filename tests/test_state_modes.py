import numpy as np

from liquid_traffic.models.lsm import LSMConfig, LSMReservoir


def test_state_mode_dimensions():
    expected = {
        "trace": 4,
        "counts": 4,
        "trace_counts": 8,
        "trace_membrane": 8,
        "trace_counts_membrane": 12,
    }
    for mode, dim in expected.items():
        reservoir = LSMReservoir(LSMConfig(input_dim=2, reservoir_size=4, state_mode=mode))
        assert reservoir.state_dim == dim


def test_counts_state_uses_recent_spike_counts():
    reservoir = LSMReservoir(
        LSMConfig(
            input_dim=1,
            reservoir_size=2,
            state_mode="counts",
            count_window=2,
            input_scale=0.0,
            recurrent_scale=0.0,
            threshold=0.0,
            seed=0,
        )
    )
    states, diagnostics = reservoir.transform(np.ones((1, 4, 1)))
    assert states.shape == (1, 2)
    # With threshold 0 and reset 0, both neurons spike at every step; count_window=2.
    np.testing.assert_allclose(states[0], np.array([2.0, 2.0]))
    assert diagnostics["state_mode"] == "counts"
    assert diagnostics["count_window"] == 2


def test_legacy_use_membrane_flag_maps_to_trace_membrane():
    reservoir = LSMReservoir(
        LSMConfig(input_dim=1, reservoir_size=3, use_membrane_in_state=True)
    )
    assert reservoir.state_mode == "trace_membrane"
    assert reservoir.state_dim == 6
