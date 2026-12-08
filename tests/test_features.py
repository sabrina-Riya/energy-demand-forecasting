import numpy as np
import pandas as pd
import pytest

from energy_forecast.features import build_tabular_dataset, feature_columns, lag_hours, warmup_hours


def make_series(n=1500, seed=0):
    idx = pd.date_range("2020-01-01", periods=n, freq="h", name="timestamp")
    rng = np.random.default_rng(seed)
    return pd.Series(30000 + 5000 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 300, n), index=idx)


@pytest.mark.parametrize("horizon", [1, 24, 48])
def test_lags_never_newer_than_forecast_origin(horizon):
    assert min(lag_hours(horizon)) >= horizon


@pytest.mark.parametrize("horizon", [1, 24, 48])
def test_features_do_not_depend_on_future_values(horizon):
    """LEAKAGE TEST: changing demand AFTER the forecast origin must not change that row's features."""
    s = make_series()
    base = build_tabular_dataset(s, horizon)
    target_time = base.index[400]
    origin = target_time - pd.Timedelta(hours=horizon)

    tampered = s.copy()
    tampered[tampered.index > origin] += 1_000_000.0  # wreck everything after the origin
    changed = build_tabular_dataset(tampered, horizon)

    cols = feature_columns(base)
    pd.testing.assert_series_equal(base.loc[target_time, cols], changed.loc[target_time, cols], check_names=False)


def test_target_is_demand_at_target_time():
    s = make_series()
    df = build_tabular_dataset(s, 24)
    assert np.allclose(df["target"], s.loc[df.index])


def test_no_nans_and_warmup_removed():
    s = make_series()
    df = build_tabular_dataset(s, 24, lstm_window=168)
    assert not df.isna().any().any()
    assert df.index[0] == s.index[warmup_hours(24, 168)]


def test_invalid_horizon_rejected():
    with pytest.raises(ValueError):
        build_tabular_dataset(make_series(), 0)
