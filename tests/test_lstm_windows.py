import numpy as np
import pandas as pd
import pytest

pytest.importorskip("keras")
from energy_forecast.lstm import WindowDataset, prepare_sequence_data  # noqa: E402


def test_window_ends_at_forecast_origin_and_target_is_correct():
    idx = pd.date_range("2020-01-01", periods=1000, freq="h")
    s = pd.Series(np.arange(1000, dtype=float) + 1000, index=idx)
    data = prepare_sequence_data(s, "2020-01-20 00:00")
    horizon, window = 24, 48
    positions = np.arange(200, 300)
    ds = WindowDataset(data, positions, horizon, window, batch_size=16)
    x, y = ds[0]
    t = positions[0]
    # last element of the window is demand at T - horizon; first is T - horizon - window + 1
    assert np.isclose(x["sequence"][0, -1, 0], data.y[t - horizon])
    assert np.isclose(x["sequence"][0, 0, 0], data.y[t - horizon - window + 1])
    assert np.isclose(y[0], data.y[t])
    assert x["sequence"].shape == (16, window, 6)


def test_scaler_uses_only_training_period():
    idx = pd.date_range("2020-01-01", periods=500, freq="h")
    s = pd.Series(np.r_[np.ones(250), np.ones(250) * 1e6], index=idx)  # huge values only AFTER train_end
    data = prepare_sequence_data(s, idx[249])
    assert np.isclose(data.mean, 1.0)
