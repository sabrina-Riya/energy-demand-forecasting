"""Data acquisition and cleaning.

Purpose
-------
Download the public PJM hourly-load dataset, then turn the raw CSV into a clean,
strictly hourly, gap-free time series. Every cleaning action is counted and
reported so nothing happens silently.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from .config import Config


def download_dataset(url: str, dest: Path, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` (skipped if it already exists)."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {url} ...")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"Could not download the dataset ({exc}).\n"
            "Manual fallback: download 'PJME_hourly.csv' from the Kaggle dataset "
            "'Hourly Energy Consumption' (robikscube/hourly-energy-consumption) "
            f"and place it at {dest}"
        ) from exc
    print(f"Saved to {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV; first column is the timestamp, second is demand in MW."""
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"Expected at least 2 columns in {path}, got {df.shape[1]}")
    df = df.iloc[:, :2].copy()
    df.columns = ["timestamp", "demand_mw"]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def clean_demand(raw: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Return a clean hourly series and a report describing what was fixed.

    Steps (each one counted in the report):
      1. sort by time (the raw file is not strictly ordered),
      2. average duplicated timestamps (daylight-saving 'fall back' hour),
      3. re-index to a complete hourly grid (exposes missing hours),
      4. mark non-positive readings as missing,
      5. fill missing hours by time-based linear interpolation.

    Outliers are deliberately NOT removed: unusual demand is exactly what the
    anomaly detector is meant to find.
    """
    s = raw.set_index("timestamp")["demand_mw"].astype(float)
    report: dict = {"raw_rows": int(len(s))}
    report["was_sorted"] = bool(s.index.is_monotonic_increasing)
    s = s.sort_index()

    report["duplicate_timestamps"] = int(s.index.duplicated().sum())
    s = s.groupby(level=0).mean()

    full_index = pd.date_range(s.index.min(), s.index.max(), freq="h", name="timestamp")
    s = s.reindex(full_index)

    invalid = s <= 0
    report["non_positive_values"] = int(invalid.sum())
    s[invalid] = float("nan")

    missing = s.isna()
    report["missing_hours_filled"] = int(missing.sum())
    if missing.any():
        run_id = (missing != missing.shift()).cumsum()
        report["longest_gap_hours"] = int(missing.groupby(run_id).sum().max())
    else:
        report["longest_gap_hours"] = 0

    s = s.interpolate(method="time", limit_direction="both")
    s.name = "demand_mw"

    report["clean_rows"] = int(len(s))
    report["start"] = str(s.index.min())
    report["end"] = str(s.index.max())
    report["min_mw"] = float(s.min())
    report["max_mw"] = float(s.max())
    report["mean_mw"] = float(s.mean())
    assert not s.isna().any()
    assert s.index.is_monotonic_increasing and s.index.is_unique
    return s, report


def load_clean_demand(cfg: Config, force_download: bool = False) -> tuple[pd.Series, dict]:
    """Download (if needed), clean, cache to ``data/processed`` and return the series."""
    raw_path = download_dataset(cfg.data_url, cfg.raw_path, force=force_download)
    raw = load_raw(raw_path)
    series, report = clean_demand(raw)
    report["raw_file_sha256"] = file_sha256(raw_path)

    cfg.processed_path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(cfg.processed_path)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.results_dir / "data_quality.json", "w") as f:
        json.dump(report, f, indent=2)
    return series, report


def read_processed(cfg: Config) -> pd.Series:
    """Read the cached clean series (used by the dashboard and EDA)."""
    df = pd.read_csv(cfg.processed_path, index_col=0, parse_dates=True)
    s = df["demand_mw"]
    s.index.name = "timestamp"
    return s
