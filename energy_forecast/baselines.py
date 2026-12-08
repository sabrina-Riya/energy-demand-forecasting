"""Baseline forecasters.

* Persistence / seasonal naive: zero-training reference points. If a trained
  model cannot beat these, it is not adding value.
* Random Forest: bagged decision trees on engineered tabular features.
* XGBoost: gradient-boosted trees with early stopping on the validation set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from .config import Config


# --------------------------------------------------------------------------- naive
def persistence_forecast(X: pd.DataFrame, horizon: int) -> pd.Series:
    """Predict the last value known at the forecast origin (demand at T - horizon)."""
    return X[f"lag_{horizon}"].rename("persistence")


def seasonal_naive_forecast(X: pd.DataFrame) -> pd.Series:
    """Predict demand at the same hour one week earlier (T - 168 h)."""
    return X["lag_168"].rename("seasonal_naive")


# --------------------------------------------------------------------- Random Forest
def train_random_forest(cfg: Config, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=cfg.rf_n_estimators,
        min_samples_leaf=cfg.rf_min_samples_leaf,
        max_features=cfg.rf_max_features,
        max_samples=cfg.rf_max_samples,
        n_jobs=-1,
        random_state=cfg.seed,
    )
    model.fit(X_train, y_train)
    return model


# ------------------------------------------------------------------------- XGBoost
def train_xgboost(
    cfg: Config,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> XGBRegressor:
    """Fit XGBoost; the validation set only decides *when to stop*, never the test set."""
    model = XGBRegressor(
        n_estimators=cfg.xgb_n_estimators,
        learning_rate=cfg.xgb_learning_rate,
        max_depth=cfg.xgb_max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=cfg.xgb_early_stopping_rounds,
        n_jobs=-1,
        random_state=cfg.seed,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def feature_importance(model, columns: list[str]) -> pd.DataFrame:
    imp = pd.Series(np.asarray(model.feature_importances_), index=columns, name="importance")
    return imp.sort_values(ascending=False).to_frame()
