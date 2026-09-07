import numpy as np

from liquid_traffic.models.lsm import LSMConfig, LSMReservoir


def test_windowed_diagnostics_rates_are_normalized_by_history():
    reservoir = LSMReservoir(
        LSMConfig(
            input_dim=1,
            reservoir_size=2,
            input_scale=0.0,
            recurrent_scale=0.0,
            seed=0,
        )
    )
    spike_matrix = np.array(
        [
            [2.0, 0.0],
            [0.0, 2.0],
        ]
    )
    states = np.zeros((2, reservoir.state_dim))
    trace_means = np.zeros(2)
    membrane_means = np.zeros(2)

    diagnostics = reservoir._activity_summary(
        spike_matrix=spike_matrix,
        states=states,
        trace_means=trace_means,
        membrane_means=membrane_means,
        history=4,
    )

    assert diagnostics["n_samples"] == 2
    assert diagnostics["total_simulation_steps"] == 8
    assert diagnostics["total_neuron_steps"] == 16
    assert diagnostics["mean_spike_rate_per_neuron_step"] == 4 / 16
    assert diagnostics["mean_neuron_spike_rate"] == 2 / 8
    assert diagnostics["max_neuron_spike_rate"] == 2 / 8
    assert diagnostics["mean_spikes_per_window"] == 2
    assert diagnostics["mean_spikes_per_step"] == 0.5


def test_continuous_diagnostics_keep_per_step_normalization():
    reservoir = LSMReservoir(
        LSMConfig(
            input_dim=1,
            reservoir_size=2,
            input_scale=0.0,
            recurrent_scale=0.0,
            seed=0,
        )
    )
    spike_matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    states = np.zeros((2, reservoir.state_dim))
    trace_means = np.zeros(2)
    membrane_means = np.zeros(2)

    diagnostics = reservoir._activity_summary(
        spike_matrix=spike_matrix,
        states=states,
        trace_means=trace_means,
        membrane_means=membrane_means,
    )

    assert diagnostics["total_simulation_steps"] == 2
    assert diagnostics["mean_spike_rate_per_neuron_step"] == 2 / 4
    assert diagnostics["mean_neuron_spike_rate"] == 1 / 2
    assert diagnostics["mean_spikes_per_step"] == 1
