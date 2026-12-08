import pandas as pd
import pytest

from energy_forecast.splits import chronological_split


def frame():
    idx = pd.date_range("2020-01-01", periods=24 * 100, freq="h")
    return pd.DataFrame({"x": range(len(idx))}, index=idx)


def test_split_is_chronological_and_disjoint():
    df = frame()
    tr, va, te = chronological_split(df, "2020-02-01 23:00", "2020-03-01 23:00")
    assert tr.index.max() < va.index.min()
    assert va.index.max() < te.index.min()
    assert len(tr) + len(va) + len(te) == len(df)
    assert not (set(tr.index) & set(va.index)) and not (set(va.index) & set(te.index))


def test_empty_split_raises():
    with pytest.raises(ValueError):
        chronological_split(frame(), "2019-01-01", "2019-06-01")


def test_bad_order_raises():
    with pytest.raises(ValueError):
        chronological_split(frame(), "2020-03-01", "2020-02-01")


def test_unsorted_index_rejected():
    with pytest.raises(ValueError):
        chronological_split(frame().iloc[::-1], "2020-02-01", "2020-03-01")
