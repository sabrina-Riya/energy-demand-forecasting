"""End-to-end training pipeline.

Examples
--------
    python -m energy_forecast.train                    # everything (default settings)
    python -m energy_forecast.train --models xgboost   # only XGBoost (+ naive baselines)
    python -m energy_forecast.train --models lstm --lstm-time-budget 600   # resumable
    python -m energy_forecast.train --quick            # fast smoke test (separate output folders)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time

import numpy as np
import pandas as pd

from .baselines import (feature_importance, persistence_forecast, seasonal_naive_forecast,
                        train_random_forest, train_xgboost)
from .config import ALL_MODELS, MODEL_LABELS, Config
from .data import load_clean_demand
from .features import build_tabular_dataset, feature_columns
from .metrics import regression_metrics
from .report import make_reports
from .results import ResultsStore
from .splits import chronological_masks, chronological_split


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate energy-demand forecasting models.")
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS),
                   help="which models to (re)train; naive baselines are cheap and always recomputed")
    p.add_argument("--horizon", type=int, default=None, help="forecast horizon in hours (default 24)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--lstm-window", type=int, default=None, help="LSTM look-back window in hours")
    p.add_argument("--lstm-epochs", type=int, default=None, help="max LSTM epochs")
    p.add_argument("--lstm-time-budget", type=float, default=None,
                   help="stop starting new LSTM epochs after this many seconds; re-run to resume")
    p.add_argument("--no-resume", action="store_true", help="ignore any LSTM checkpoint and start over")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny/fast settings for a smoke test")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.quick:
        cfg = dataclasses.replace(cfg, rf_n_estimators=20, xgb_n_estimators=200, lstm_window=48,
                                  lstm_units=16, lstm_max_epochs=2, output_tag="_quick")
    overrides = {"horizon": args.horizon, "seed": args.seed, "lstm_window": args.lstm_window,
                 "lstm_max_epochs": args.lstm_epochs}
    return dataclasses.replace(cfg, **{k: v for k, v in overrides.items() if v is not None})


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = build_config(args)
    set_seeds(cfg.seed)
    wanted = set(args.models)

    # 1. data ---------------------------------------------------------------------------------------
    demand, quality = load_clean_demand(cfg, force_download=args.force_download)
    print("Data quality report:", json.dumps({k: v for k, v in quality.items() if k != "raw_file_sha256"}))

    # 2. features + chronological split --------------------------------------------------------------------
    df = build_tabular_dataset(demand, cfg.horizon, cfg.lstm_window)
    cols = feature_columns(df)
    train, val, test = chronological_split(df, cfg.train_end, cfg.val_end)
    print(f"Horizon: {cfg.horizon} h | features: {len(cols)} | rows -> "
          f"train {len(train):,} ({train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}), "
          f"val {len(val):,} ({val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}), "
          f"test {len(test):,} ({test.index.min():%Y-%m-%d} to {test.index.max():%Y-%m-%d})")

    store = ResultsStore(cfg)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)

    def save(key: str, val_pred: pd.Series, test_pred: pd.Series) -> None:
        store.update(key, val_pred.rename(key), test_pred.rename(key), val["target"], test["target"])
        m = regression_metrics(test["target"], test_pred)
        print(f"  [{MODEL_LABELS[key]}] test MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}  R2={m['R2']:.4f}")

    # 3. naive baselines (no training; reference points) -------------------------------------------------------
    for key, fn in (("persistence", lambda X: persistence_forecast(X, cfg.horizon)),
                    ("seasonal_naive", seasonal_naive_forecast)):
        if key in wanted:
            save(key, fn(val), fn(test))

    # 4. Random Forest -------------------------------------------------------------------------------------------------
    if "random_forest" in wanted:
        t0 = time.time()
        print("Training Random Forest ...")
        rf = train_random_forest(cfg, train[cols], train["target"])
        save("random_forest", pd.Series(rf.predict(val[cols]), index=val.index),
             pd.Series(rf.predict(test[cols]), index=test.index))
        feature_importance(rf, cols).to_csv(cfg.results_dir / "feature_importance_random_forest.csv")
        print(f"  done in {time.time() - t0:.0f}s")

    # 5. XGBoost -----------------------------------------------------------------------------------------------------------
    if "xgboost" in wanted:
        t0 = time.time()
        print("Training XGBoost ...")
        xgb = train_xgboost(cfg, train[cols], train["target"], val[cols], val["target"])
        save("xgboost", pd.Series(xgb.predict(val[cols]), index=val.index),
             pd.Series(xgb.predict(test[cols]), index=test.index))
        xgb.save_model(cfg.models_dir / "xgboost.json")
        feature_importance(xgb, cols).to_csv(cfg.results_dir / "feature_importance_xgboost.csv")
        print(f"  best iteration: {xgb.best_iteration}; done in {time.time() - t0:.0f}s")

    # 6. LSTM ------------------------------------------------------------------------------------------------------------------
    if "lstm" in wanted:
        run_lstm(cfg, args, demand, df, save)

    # 7. metrics, anomaly detection, figures ----------------------------------------------------------------------------------
    make_reports(cfg)


def run_lstm(cfg: Config, args, demand: pd.Series, df: pd.DataFrame, save) -> None:
    import keras  # imported lazily so the tree-model path works without TensorFlow

    from .lstm import (build_lstm_model, make_datasets, predict_mw, prepare_sequence_data, train_lstm)

    keras.utils.set_random_seed(cfg.seed)
    masks = chronological_masks(df.index, cfg.train_end, cfg.val_end)
    data = prepare_sequence_data(demand, cfg.train_end)  # scaler fitted on training period only
    train_ds, val_ds, test_ds = make_datasets(data, df.index, masks, cfg.horizon, cfg.lstm_window,
                                              cfg.lstm_batch_size, cfg.seed)
    ckpt_dir = cfg.models_dir / f"lstm_ckpt_h{cfg.horizon}_w{cfg.lstm_window}"
    print(f"Training LSTM (window={cfg.lstm_window} h, units={cfg.lstm_units}, "
          f"max epochs={cfg.lstm_max_epochs}); checkpoints in {ckpt_dir}")
    outcome = train_lstm(
        lambda: build_lstm_model(cfg.lstm_window, cfg.lstm_units, cfg.lstm_dropout, cfg.lstm_lr),
        train_ds, val_ds, ckpt_dir, max_epochs=cfg.lstm_max_epochs, patience=cfg.lstm_patience,
        max_seconds=args.lstm_time_budget, resume=not args.no_resume)
    if not outcome.finished:
        print("LSTM training paused (time budget reached). Re-run the same command to resume; "
              "LSTM results are not stored until training finishes.")
        return
    pd.DataFrame(outcome.history).to_csv(cfg.results_dir / "lstm_history.csv", index=False)
    outcome.model.save(cfg.models_dir / "lstm_final.keras")
    (cfg.models_dir / "lstm_scaler.json").write_text(json.dumps({"mean": data.mean, "std": data.std}))
    print(f"  best epoch: {outcome.best_epoch}")
    save("lstm", predict_mw(outcome.model, val_ds, data), predict_mw(outcome.model, test_ds, data))


if __name__ == "__main__":
    main()
