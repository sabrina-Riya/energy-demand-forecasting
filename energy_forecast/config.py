"""Central configuration.

Everything that changes the experiment (forecast horizon, split dates, model
hyper-parameters, random seed) lives here so results are reproducible and
easy to audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# PJM Interconnection "East" region hourly load (MW), 2002-2018.
# Original data: PJM Interconnection (https://www.pjm.com/markets-and-operations/data-miner).
# This is a public mirror of the widely used Kaggle copy of that data.
DATA_URL = (
    "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/"
    "master/data/PJME_hourly.csv"
)

# Internal model keys -> human readable labels (used in tables, plots, dashboard).
MODEL_LABELS = {
    "persistence": "Persistence (value at forecast origin)",
    "seasonal_naive": "Seasonal naive (same hour last week)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
}
NAIVE_MODELS = ("persistence", "seasonal_naive")
ML_MODELS = ("random_forest", "xgboost", "lstm")
ALL_MODELS = NAIVE_MODELS + ML_MODELS


@dataclass
class Config:
    # ---- data -------------------------------------------------------------
    data_url: str = DATA_URL
    raw_filename: str = "PJME_hourly.csv"

    # ---- task -------------------------------------------------------------
    horizon: int = 24  # forecast demand this many hours after the last observation

    # ---- chronological split (split is by *target* timestamp) -------------
    train_end: str = "2014-12-31 23:00"
    val_end: str = "2016-12-31 23:00"
    # everything after val_end is the test set

    # ---- reproducibility ---------------------------------------------------
    seed: int = 42

    # ---- Random Forest -------------------------------------------------------
    rf_n_estimators: int = 150
    rf_min_samples_leaf: int = 5
    rf_max_features: float = 0.5
    rf_max_samples: float = 0.5  # each tree sees a random 50% of rows (faster, regularising)

    # ---- XGBoost -------------------------------------------------------------
    xgb_n_estimators: int = 2000  # upper bound; early stopping picks the real number
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 6
    xgb_early_stopping_rounds: int = 50

    # ---- LSTM ----------------------------------------------------------------
    lstm_window: int = 168  # look-back window in hours (one week)
    lstm_units: int = 64
    lstm_dropout: float = 0.1
    lstm_batch_size: int = 256
    lstm_lr: float = 1e-3
    lstm_max_epochs: int = 30
    lstm_patience: int = 5

    # ---- anomaly detection ---------------------------------------------------
    anomaly_threshold: float = 4.0  # robust z-score threshold

    # ---- output location ------------------------------------------------------
    output_tag: str = ""  # e.g. "_quick" writes to results_quick/, models_quick/, ...

    # ---- paths ---------------------------------------------------------------
    @property
    def raw_path(self) -> Path:
        return ROOT / "data" / "raw" / self.raw_filename

    @property
    def processed_path(self) -> Path:
        return ROOT / "data" / "processed" / "pjme_hourly_clean.csv"

    @property
    def results_dir(self) -> Path:
        return ROOT / f"results{self.output_tag}"

    @property
    def models_dir(self) -> Path:
        return ROOT / f"models{self.output_tag}"

    @property
    def figures_dir(self) -> Path:
        return ROOT / "reports" / f"figures{self.output_tag}"

    def signature(self) -> dict:
        """Settings that, if changed, make previously stored predictions stale."""
        return {
            "horizon": self.horizon,
            "train_end": self.train_end,
            "val_end": self.val_end,
            "lstm_window": self.lstm_window,
        }
