"""Evaluation metrics: MAE, RMSE, R² (plus MAPE for interpretability)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def metrics_table(actual, predictions: dict) -> pd.DataFrame:
    """One row per model; rows sorted by RMSE (lower is better)."""
    rows = {name: regression_metrics(actual, pred) for name, pred in predictions.items()}
    return pd.DataFrame(rows).T.sort_values("RMSE")
