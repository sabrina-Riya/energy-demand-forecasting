"""Leakage-safe feature engineering.

Forecasting setup
-----------------
We forecast demand at target time ``T`` using only information available at the
*forecast origin* ``T - horizon``. With the default ``horizon=24`` this is a
"day-ahead" forecast issued 24 hours before the hour being predicted.

Rules that prevent leakage:
  * lag features use lags >= horizon (nothing newer than the origin);
  * rolling statistics are computed on the series shifted by ``horizon``;
  * calendar features (hour, weekday, holiday...) describe the target time and
    are legitimately known in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

RECENT_OFFSETS = (0, 1, 2, 3, 6, 12)  # hours beyond the horizon
LONG_LAGS = (48, 72, 168, 336)  # 2 d, 3 d, 1 week, 2 weeks
ROLLING_LONG = 168

CALENDAR_CYCLIC = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
CALENDAR_FLAGS = ["is_weekend", "is_holiday"]
CALENDAR_COLUMNS = ["hour", "dayofweek", "month", "dayofyear"] + CALENDAR_FLAGS + CALENDAR_CYCLIC


def lag_hours(horizon: int) -> list[int]:
    """Lags (in hours, relative to the target time) that are legal for this horizon."""
    lags = {horizon + k for k in RECENT_OFFSETS} | {lag for lag in LONG_LAGS if lag >= horizon}
    return sorted(lags)


def warmup_hours(horizon: int, lstm_window: int = 168) -> int:
    """Rows at the start of the series that cannot have a full history.

    The same value is used for the tabular models and the LSTM so that every
    model is evaluated on exactly the same target timestamps.
    """
    return max(max(lag_hours(horizon)), horizon + ROLLING_LONG, horizon + lstm_window)


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar descriptors of each timestamp in ``index`` (all known in advance)."""
    hours = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()
    holidays = USFederalHolidayCalendar().holidays(
        start=index.min().normalize(), end=index.max().normalize()
    )
    out = pd.DataFrame(
        {
            "hour": hours,
            "dayofweek": dow,
            "month": index.month.to_numpy(),
            "dayofyear": doy,
            "is_weekend": (dow >= 5).astype(int),
            "is_holiday": index.normalize().isin(holidays).astype(int),
            "hour_sin": np.sin(2 * np.pi * hours / 24),
            "hour_cos": np.cos(2 * np.pi * hours / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=index,
    )
    return out


def build_tabular_dataset(demand: pd.Series, horizon: int, lstm_window: int = 168) -> pd.DataFrame:
    """Feature matrix + ``target`` column, indexed by *target* timestamp."""
    if not 1 <= horizon <= 168:
        raise ValueError("horizon must be between 1 and 168 hours")

    feats = calendar_features(demand.index)
    for lag in lag_hours(horizon):
        feats[f"lag_{lag}"] = demand.shift(lag)

    at_origin = demand.shift(horizon)  # what was known when the forecast was issued
    feats["roll_mean_24"] = at_origin.rolling(24).mean()
    feats["roll_std_24"] = at_origin.rolling(24).std()
    feats["roll_mean_168"] = at_origin.rolling(ROLLING_LONG).mean()
    feats["target"] = demand

    feats = feats.iloc[warmup_hours(horizon, lstm_window):]
    if feats.isna().any().any():
        raise ValueError("Unexpected NaNs after warm-up; check input series for gaps.")
    return feats


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "target"]
