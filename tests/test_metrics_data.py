import numpy as np
import pandas as pd

from energy_forecast.data import clean_demand
from energy_forecast.metrics import regression_metrics


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1


def test_known_values():
    m = regression_metrics([10, 20], [12, 16])
    assert np.isclose(m["MAE"], 3.0) and np.isclose(m["RMSE"], np.sqrt(10.0))


def test_clean_demand_sorts_dedups_and_fills_gaps():
    ts = pd.to_datetime(["2020-01-01 03:00", "2020-01-01 00:00", "2020-01-01 01:00",
                         "2020-01-01 01:00", "2020-01-01 04:00"])  # unsorted, duplicate, 02:00 missing
    raw = pd.DataFrame({"timestamp": ts, "demand_mw": [300.0, 100.0, 150.0, 170.0, 400.0]})
    s, rep = clean_demand(raw)
    assert rep["duplicate_timestamps"] == 1 and rep["missing_hours_filled"] == 1 and not rep["was_sorted"]
    assert len(s) == 5 and s.index.is_monotonic_increasing and not s.isna().any()
    assert np.isclose(s.loc["2020-01-01 01:00"], 160.0)   # duplicates averaged
    assert np.isclose(s.loc["2020-01-01 02:00"], 230.0)   # linear interpolation
