"""Exploratory data analysis: figures + a short data-quality summary.

Run:  python -m energy_forecast.eda
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import Config  # noqa: E402
from .data import load_clean_demand  # noqa: E402

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def run_eda(cfg: Config, demand: pd.Series | None = None) -> None:
    if demand is None:
        demand, _ = load_clean_demand(cfg)
    out = cfg.figures_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Whole series with the chronological split shaded -------------------------------
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(demand.index, demand.values, lw=0.3, color="tab:blue")
    t_end, v_end = pd.Timestamp(cfg.train_end), pd.Timestamp(cfg.val_end)
    ax.axvspan(demand.index.min(), t_end, color="tab:green", alpha=0.08, label="train")
    ax.axvspan(t_end, v_end, color="tab:orange", alpha=0.15, label="validation")
    ax.axvspan(v_end, demand.index.max(), color="tab:red", alpha=0.10, label="test")
    ax.set(title="PJM East hourly electricity demand and chronological split", ylabel="Demand (MW)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out / "eda_overview_split.png"); plt.close(fig)

    # 2. Daily/weekly profile heatmap (hour x weekday) ---------------------------------------
    prof = demand.groupby([demand.index.dayofweek, demand.index.hour]).mean().unstack(0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    im = axes[0].imshow(prof.values, aspect="auto", cmap="viridis", origin="lower")
    axes[0].set(title="Mean demand by hour and weekday (MW)", xlabel="Weekday", ylabel="Hour of day",
                xticks=range(7), xticklabels=DOW)
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0])
    for d in range(7):
        axes[1].plot(prof.index, prof[d], label=DOW[d], ls="--" if d >= 5 else "-")
    axes[1].set(title="Average daily load profile", xlabel="Hour of day", ylabel="Demand (MW)")
    axes[1].legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "eda_daily_weekly_profile.png"); plt.close(fig)

    # 3. Seasonality and long-term trend ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    monthly = demand.groupby(demand.index.month).mean()
    axes[0].bar(monthly.index, monthly.values, color="tab:blue")
    axes[0].set(title="Mean demand by calendar month", xlabel="Month", ylabel="Demand (MW)", xticks=range(1, 13))
    full_years = demand[demand.index.year < demand.index.year.max()]  # last year is partial
    yearly = full_years.groupby(full_years.index.year).mean()
    axes[1].plot(yearly.index, yearly.values, marker="o")
    axes[1].set(title="Mean demand per full year (long-term trend)", xlabel="Year", ylabel="Demand (MW)")
    fig.tight_layout(); fig.savefig(out / "eda_seasonality_trend.png"); plt.close(fig)

    # 4. Distribution + autocorrelation --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(demand.values, bins=80, color="tab:purple", alpha=0.8)
    axes[0].set(title="Distribution of hourly demand", xlabel="Demand (MW)", ylabel="Hours")
    lags = np.arange(1, 337)
    acf = [demand.autocorr(int(k)) for k in lags]
    axes[1].plot(lags, acf)
    for k in (24, 168):
        axes[1].axvline(k, color="red", ls=":", alpha=0.7)
    axes[1].set(title="Autocorrelation (peaks at 24 h and 168 h)", xlabel="Lag (hours)", ylabel="Autocorrelation")
    fig.tight_layout(); fig.savefig(out / "eda_distribution_autocorrelation.png"); plt.close(fig)

    print(f"EDA figures written to {out}")


if __name__ == "__main__":
    run_eda(Config())
