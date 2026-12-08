import numpy as np
import pandas as pd

from energy_forecast.anomaly import ResidualAnomalyDetector, group_events, injection_test


def residual_series(n=24 * 200, seed=1):
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    return pd.Series(np.random.default_rng(seed).normal(0, 1000, n), index=idx)


def test_detects_injected_spike_and_drop():
    res = residual_series()
    det = ResidualAnomalyDetector(threshold=4).fit(res.iloc[:2000])
    pred = pd.Series(30000.0, index=res.index)
    actual = pred + res
    actual.iloc[3000] += 12000
    actual.iloc[3500] -= 12000
    out = det.detect(actual, pred)
    assert out["is_anomaly"].iloc[3000] and out.loc[out.index[3000], "direction"] == "spike"
    assert out["is_anomaly"].iloc[3500] and out.loc[out.index[3500], "direction"] == "drop"


def test_false_alarm_rate_is_low_on_normal_noise():
    res = residual_series()
    det = ResidualAnomalyDetector(threshold=4).fit(res.iloc[:2000])
    rate = det.score(res.iloc[2000:]).abs().gt(4).mean()
    assert rate < 0.005


def test_events_merge_consecutive_hours():
    idx = pd.date_range("2020-01-01", periods=10, freq="h")
    det = pd.DataFrame({"actual": 0.0, "predicted": 0.0, "residual": 1.0, "score": 5.0,
                        "is_anomaly": [False, True, True, True, False, False, False, True, False, False],
                        "direction": "spike"}, index=idx)
    ev = group_events(det)
    assert list(ev["hours"]) == [3, 1]


def test_no_events_when_nothing_flagged():
    idx = pd.date_range("2020-01-01", periods=5, freq="h")
    det = pd.DataFrame({"is_anomaly": False, "score": 0.0, "residual": 0.0, "direction": ""}, index=idx)
    assert group_events(det).empty


def test_injection_detection_rate_grows_with_magnitude():
    res = residual_series()
    pred = pd.Series(30000.0, index=res.index)
    det = ResidualAnomalyDetector(threshold=4).fit(res.iloc[:2000])
    actual = (pred + res).iloc[2000:]
    out = injection_test(actual, pred.iloc[2000:], det, magnitudes=(0.01, 0.3))
    assert out["detection_rate"].iloc[1] > out["detection_rate"].iloc[0]
