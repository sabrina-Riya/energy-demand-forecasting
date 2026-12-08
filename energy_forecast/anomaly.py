"""Residual-based anomaly detection.

Idea
----
A good forecaster explains normal demand. When actual demand differs from the
forecast by much more than the model usually errs, something unusual happened
(extreme weather, outage, holiday effect, metering problem...).

Method
------
1. Compute residuals = actual - predicted on the VALIDATION period (data the
   model did not train on, so residuals reflect honest forecast error).
2. For each hour of day learn a robust centre (median) and scale (1.4826 x MAD).
   Forecast error is larger at peak hours, so a single global threshold would be unfair.
3. Score new residuals: ``z = (residual - median_h) / scale_h``.
4. Flag points with ``|z| > threshold`` and merge consecutive flags into events.

Limitation: the dataset has no ground-truth anomaly labels, so we cannot report
real precision/recall. ``injection_test`` gives a controlled sanity check instead.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826  # makes MAD comparable to a standard deviation for normal data


@dataclass
class ResidualAnomalyDetector:
    threshold: float = 4.0
    by_hour: bool = True
    center_: pd.Series | None = field(default=None, repr=False)
    scale_: pd.Series | None = field(default=None, repr=False)
    global_center_: float = 0.0
    global_scale_: float = 1.0

    def fit(self, residuals: pd.Series) -> "ResidualAnomalyDetector":
        residuals = residuals.dropna()
        if len(residuals) < 48:
            raise ValueError("Need at least 48 residuals to fit the detector.")
        self.global_center_ = float(residuals.median())
        self.global_scale_ = float(MAD_TO_SIGMA * (residuals - self.global_center_).abs().median())
        if self.by_hour:
            grp = residuals.groupby(residuals.index.hour)
            self.center_ = grp.median()
            self.scale_ = grp.apply(lambda r: MAD_TO_SIGMA * (r - r.median()).abs().median())
        return self

    def _params(self, index: pd.DatetimeIndex):
        if self.by_hour and self.center_ is not None:
            hours = index.hour
            center = self.center_.reindex(hours).fillna(self.global_center_).to_numpy()
            scale = self.scale_.reindex(hours).fillna(self.global_scale_).to_numpy()
        else:
            center = np.full(len(index), self.global_center_)
            scale = np.full(len(index), self.global_scale_)
        return center, np.maximum(scale, 1e-9)

    def score(self, residuals: pd.Series) -> pd.Series:
        """Robust z-score of each residual (signed)."""
        center, scale = self._params(residuals.index)
        return pd.Series((residuals.to_numpy() - center) / scale, index=residuals.index, name="score")

    def detect(self, actual: pd.Series, predicted: pd.Series) -> pd.DataFrame:
        residual = actual - predicted
        score = self.score(residual)
        out = pd.DataFrame(
            {"actual": actual, "predicted": predicted, "residual": residual, "score": score}
        )
        out["is_anomaly"] = out["score"].abs() > self.threshold
        out["direction"] = np.where(out["is_anomaly"], np.where(out["residual"] > 0, "spike", "drop"), "")
        return out


EVENT_COLUMNS = ["start", "end", "hours", "direction", "peak_score", "peak_residual_mw"]


def group_events(detections: pd.DataFrame, max_gap_hours: int = 1) -> pd.DataFrame:
    """Merge flagged hours that are at most ``max_gap_hours`` apart into events."""
    flagged = detections[detections["is_anomaly"]]
    if flagged.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    new_event = flagged.index.to_series().diff() > pd.Timedelta(hours=max_gap_hours)
    event_id = new_event.cumsum().to_numpy()
    rows = []
    for _, g in flagged.groupby(event_id):
        peak = g["score"].abs().idxmax()
        rows.append(
            {
                "start": g.index.min(),
                "end": g.index.max(),
                "hours": len(g),
                "direction": g.loc[peak, "direction"],
                "peak_score": float(g.loc[peak, "score"]),
                "peak_residual_mw": float(g.loc[peak, "residual"]),
            }
        )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def injection_test(actual: pd.Series, predicted: pd.Series, detector: ResidualAnomalyDetector,
                   magnitudes=(0.05, 0.10, 0.20, 0.30), n_points: int = 500, seed: int = 0) -> pd.DataFrame:
    """Controlled sanity check with SYNTHETIC anomalies (not real labels).

    For each magnitude, multiply randomly chosen, not-already-flagged actual values by
    ``1 +/- magnitude`` and measure how many are detected. This shows how large a
    deviation the detector can see; it does not measure accuracy on real anomalies.
    """
    rng = np.random.default_rng(seed)
    base_score = detector.score(actual - predicted)
    clean_pos = np.flatnonzero(base_score.abs().to_numpy() <= detector.threshold)
    rows = []
    for mag in magnitudes:
        pos = rng.choice(clean_pos, size=min(n_points, len(clean_pos)), replace=False)
        sign = rng.choice([-1.0, 1.0], size=len(pos))
        perturbed = actual.iloc[pos] * (1 + sign * mag)
        z = detector.score(perturbed - predicted.iloc[pos])
        rows.append({"injected_magnitude_%": mag * 100, "n_injected": len(pos),
                     "detection_rate": float((z.abs() > detector.threshold).mean())})
    return pd.DataFrame(rows)
