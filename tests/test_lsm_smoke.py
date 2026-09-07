import numpy as np

from liquid_traffic.models.lsm import LSMConfig, LSMReadoutRegressor, LSMReservoir


def test_lsm_smoke_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 6, 4))
    y = rng.normal(size=(30, 3))

    reservoir = LSMReservoir(
        LSMConfig(
            input_dim=4,
            reservoir_size=25,
            connectivity=0.2,
            input_scale=0.8,
            recurrent_scale=0.5,
            seed=1,
        )
    )
    model = LSMReadoutRegressor(reservoir, ridge_alpha=1.0).fit(X, y)
    pred, diagnostics = model.predict(X[:5])

    assert pred.shape == (5, 3)
    assert "mean_spike_rate_per_neuron_step" in diagnostics
