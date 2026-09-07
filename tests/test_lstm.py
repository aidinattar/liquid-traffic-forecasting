import numpy as np
import pytest

pytest.importorskip("torch")

from liquid_traffic.models.lstm import LSTMConfig, LSTMForecaster  # noqa: E402


def test_fit_predict_shapes_and_finite():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 10, 4))
    y = rng.normal(size=(40, 3))

    model = LSTMForecaster(LSTMConfig(input_dim=4, horizon=3, hidden_size=8, num_layers=2, epochs=2), device="cpu")
    pred = model.fit(X, y).predict(X[:5])

    assert pred.shape == (5, 3)
    assert np.all(np.isfinite(pred))
    assert model.n_parameters > 0


def test_rejects_wrong_input_dim():
    model = LSTMForecaster(LSTMConfig(input_dim=4, horizon=2, hidden_size=8, num_layers=1, epochs=1), device="cpu")
    with pytest.raises(ValueError):
        model.fit(np.zeros((5, 10, 3)), np.zeros((5, 2)))