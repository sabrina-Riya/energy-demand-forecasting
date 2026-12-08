"""Turns stored predictions into metrics tables, anomaly outputs and figures.

Run on its own after (partial) training:  python -m energy_forecast.report
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .anomaly import ResidualAnomalyDetector, group_events, injection_test  # noqa: E402
from .config import ML_MODELS, MODEL_LABELS, Config  # noqa: E402
from .metrics import metrics_table  # noqa: E402
from .results import ResultsStore  # noqa: E402

COLORS = {"random_forest": "tab:green", "xgboost": "tab:orange", "lstm": "tab:red",
          "persistence": "tab:gray", "seasonal_naive": "tab:purple"}


def _models_in(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_LABELS if m in df.columns]


def to_markdown(df: pd.DataFrame, index_name: str = "Model") -> str:
    """Tiny markdown-table writer (avoids the optional `tabulate` dependency)."""
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * len(df.columns)) + "|"]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}" for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def select_best_model(val_metrics: pd.DataFrame) -> str | None:
    """Best trained (non-naive) model by VALIDATION RMSE, so the test set is never used to choose."""
    candidates = [m for m in ML_MODELS if m in val_metrics.index]
    return min(candidates, key=lambda m: val_metrics.loc[m, "RMSE"]) if candidates else None


def make_reports(cfg: Config) -> dict:
    store = ResultsStore(cfg)
    val, test = store.load()
    models = _models_in(test)
    out = cfg.results_dir

    # ---- metrics ---------------------------------------------------------------------------
    test_m = metrics_table(test["actual"], {m: test[m] for m in models})
    val_m = metrics_table(val["actual"], {m: val[m] for m in models})
    test_m.rename(index=MODEL_LABELS).to_csv(out / "metrics_test.csv", index_label="Model")
    val_m.rename(index=MODEL_LABELS).to_csv(out / "metrics_validation.csv", index_label="Model")
    (out / "metrics_test.md").write_text(to_markdown(test_m.rename(index=MODEL_LABELS)) + "\n")
    print("\nTEST-set metrics (sorted by RMSE; lower MAE/RMSE and higher R2 are better):")
    print(test_m.rename(index=MODEL_LABELS).round(3).to_string())

    best = select_best_model(val_m)
    summary: dict = {"best_model_by_validation_rmse": best, "horizon_hours": cfg.horizon}
    if best is None:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    # ---- anomaly detection --------------------------------------------------------------------
    detector = ResidualAnomalyDetector(threshold=cfg.anomaly_threshold).fit(val["actual"] - val[best])
    val_flags = detector.detect(val["actual"], val[best])
    det = detector.detect(test["actual"], test[best])
    events = group_events(det)
    det.to_csv(out / "anomalies_test.csv", index_label="timestamp")
    events.to_csv(out / "anomaly_events_test.csv", index=False)
    inj = injection_test(test["actual"], test[best], detector)
    inj.to_csv(out / "anomaly_injection_test.csv", index=False)
    summary["anomaly"] = {
        "model_used": best, "threshold": cfg.anomaly_threshold,
        "validation_flag_rate": float(val_flags["is_anomaly"].mean()),
        "test_flagged_hours": int(det["is_anomaly"].sum()),
        "test_flag_rate": float(det["is_anomaly"].mean()),
        "test_events": int(len(events)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest model by validation RMSE: {MODEL_LABELS[best]}")
    print(f"Anomalies on test: {summary['anomaly']['test_flagged_hours']} flagged hours "
          f"in {summary['anomaly']['test_events']} events "
          f"({summary['anomaly']['test_flag_rate']:.2%} of hours; validation flag rate "
          f"{summary['anomaly']['validation_flag_rate']:.2%})")

    # ---- figures ----------------------------------------------------------------------------------
    make_figures(cfg, test, test_m, det, events, models, best)
    return summary


def _window(test: pd.DataFrame, start: pd.Timestamp, days: int = 14) -> pd.DataFrame:
    return test.loc[start: start + pd.Timedelta(days=days) - pd.Timedelta(hours=1)]


def make_figures(cfg, test, test_m, det, events, models, best) -> None:
    fig_dir = cfg.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
    ml = [m for m in models if m in ML_MODELS]

    # Actual vs predicted: two fixed, rule-based windows (NOT cherry-picked):
    # the first 14 days of the test set, and the first 14 days of the first July in it.
    starts = {"start of test set": test.index.min()}
    july = test.index[test.index.month == 7]
    if len(july):
        starts["first July in test set"] = july.min().normalize()
    fig, axes = plt.subplots(len(starts), 1, figsize=(12, 4.2 * len(starts)), squeeze=False)
    for ax, (label, start) in zip(axes[:, 0], starts.items()):
        w = _window(test, start)
        ax.plot(w.index, w["actual"], color="black", lw=1.8, label="Actual")
        for m in ml:
            ax.plot(w.index, w[m], lw=1.1, color=COLORS[m], label=MODEL_LABELS[m])
        ax.set(title=f"Actual vs predicted demand ({cfg.horizon} h ahead), 14 days from {label}: {start:%Y-%m-%d}",
               ylabel="Demand (MW)")
        ax.legend(ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(fig_dir / "actual_vs_predicted.png"); plt.close(fig)

    # Metric comparison bars
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    labels = [MODEL_LABELS[m].split(" (")[0] for m in test_m.index]
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        ax.bar(labels, test_m[metric], color=[COLORS[m] for m in test_m.index])
        ax.set_title(f"Test {metric}" + (" (MW, lower is better)" if metric != "R2" else " (higher is better)"))
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout(); fig.savefig(fig_dir / "metrics_comparison.png"); plt.close(fig)

    # Error by hour of day
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in ml:
        mae_h = (test["actual"] - test[m]).abs().groupby(test.index.hour).mean()
        ax.plot(mae_h.index, mae_h.values, marker="o", ms=3, color=COLORS[m], label=MODEL_LABELS[m])
    ax.set(title="Test MAE by hour of day", xlabel="Hour of day", ylabel="MAE (MW)")
    ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "error_by_hour.png"); plt.close(fig)

    # Anomalies on the test set
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].plot(det.index, det["actual"], lw=0.5, color="tab:blue", label="Actual")
    flagged = det[det["is_anomaly"]]
    axes[0].scatter(flagged.index, flagged["actual"], s=14, color="red", zorder=3, label="Flagged anomaly")
    axes[0].set(title=f"Residual-based anomalies on the test set (model: {MODEL_LABELS[best]}, "
                      f"threshold |z| > {cfg.anomaly_threshold:g})", ylabel="Demand (MW)")
    axes[0].legend(loc="upper right")
    axes[1].plot(det.index, det["score"], lw=0.5, color="tab:gray")
    axes[1].axhline(cfg.anomaly_threshold, color="red", ls="--"); axes[1].axhline(-cfg.anomaly_threshold, color="red", ls="--")
    axes[1].set(title="Robust residual score", ylabel="z-score")
    fig.tight_layout(); fig.savefig(fig_dir / "anomalies_test.png"); plt.close(fig)

    # Feature importance + LSTM training curve (if available)
    for name in ("xgboost", "random_forest"):
        path = cfg.results_dir / f"feature_importance_{name}.csv"
        if path.exists():
            imp = pd.read_csv(path, index_col=0)["importance"].head(12)[::-1]
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.barh(imp.index, imp.values, color=COLORS[name])
            ax.set_title(f"{MODEL_LABELS[name]}: top features")
            fig.tight_layout(); fig.savefig(fig_dir / f"feature_importance_{name}.png"); plt.close(fig)
    hist_path = cfg.results_dir / "lstm_history.csv"
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(h["epoch"], h["loss"], label="train loss"); ax.plot(h["epoch"], h["val_loss"], label="validation loss")
        ax.set(title="LSTM training curve (MSE on standardised demand)", xlabel="Epoch", ylabel="MSE")
        ax.legend()
        fig.tight_layout(); fig.savefig(fig_dir / "lstm_training_curve.png"); plt.close(fig)
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    make_reports(Config())
