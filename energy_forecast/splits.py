"""Chronological train / validation / test split.

Random shuffling would let a model "see the future" (e.g. train on Tuesday and
test on the Monday before it), producing over-optimistic scores. We therefore
split strictly by time and verify the ordering with assertions.
"""
from __future__ import annotations

import pandas as pd


def chronological_masks(index: pd.DatetimeIndex, train_end: str, val_end: str):
    """Boolean masks (train, val, test) over ``index``."""
    train_end_ts, val_end_ts = pd.Timestamp(train_end), pd.Timestamp(val_end)
    if not train_end_ts < val_end_ts:
        raise ValueError("train_end must be earlier than val_end")
    train = index <= train_end_ts
    val = (index > train_end_ts) & (index <= val_end_ts)
    test = index > val_end_ts
    for name, mask in (("train", train), ("validation", val), ("test", test)):
        if not mask.any():
            raise ValueError(f"The {name} split is empty; adjust train_end / val_end.")
    return train, val, test


def chronological_split(df: pd.DataFrame, train_end: str, val_end: str):
    """Split a time-indexed frame into (train, val, test) and verify no overlap."""
    if not df.index.is_monotonic_increasing:
        raise ValueError("Index must be sorted chronologically before splitting.")
    m_train, m_val, m_test = chronological_masks(df.index, train_end, val_end)
    train, val, test = df[m_train], df[m_val], df[m_test]
    assert train.index.max() < val.index.min() <= val.index.max() < test.index.min()
    assert len(train) + len(val) + len(test) == len(df)
    return train, val, test
