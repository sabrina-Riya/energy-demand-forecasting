<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/a83986f6-e5f5-45d3-aa39-b8058068e270" /># ⚡ Energy Demand Forecasting & Anomaly Detection System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sabrina-Riya/energy-demand-forecasting/blob/main/notebooks/colab_run.ipynb)

An end-to-end machine-learning project that forecasts **hourly electricity demand 24 hours ahead** and flags
**unusual demand** using forecast errors. It compares **Random Forest, XGBoost and an LSTM** against honest
naive baselines, uses a **leakage-safe chronological split**, and ships an **interactive Streamlit dashboard**.

![Dashboard – forecast tab](docs/dashboard_forecast.png)

> **Honesty note.** Every number in this README was produced by running the code in this repository
> (single run, `seed=42`). Nothing is estimated or copied from elsewhere. Limitations are listed explicitly
> [below](#limitations--honest-caveats).

---

## Table of contents
1. [What this project does](#what-this-project-does)
2. [Dataset](#dataset)
3. [Problem setup & how data leakage is prevented](#problem-setup--how-data-leakage-is-prevented)
4. [Project structure](#project-structure)
5. [Quick start (local)](#quick-start-local)
6. [Running on Google Colab](#running-on-google-colab)
7. [Methodology](#methodology)
8. [Results](#results)
9. [Anomaly detection](#anomaly-detection)
10. [Dashboard](#dashboard)
11. [Testing](#testing)
12. [Limitations & honest caveats](#limitations--honest-caveats)
13. [Future work](#future-work)
14. [Reproducibility notes](#reproducibility-notes)

---

## What this project does

| Stage | What happens | Code |
|---|---|---|
| 1. Data | Download the public PJM hourly-load dataset, sort, de-duplicate, fill gaps, log every fix | `energy_forecast/data.py` |
| 2. EDA | Seasonality, daily/weekly profile, trend, autocorrelation, split diagram | `energy_forecast/eda.py` |
| 3. Features | Calendar, lag, and rolling features – all available at forecast time | `energy_forecast/features.py` |
| 4. Split | Strict chronological train / validation / test | `energy_forecast/splits.py` |
| 5. Models | Persistence, seasonal-naive, Random Forest, XGBoost, LSTM | `baselines.py`, `lstm.py` |
| 6. Evaluation | MAE, RMSE, R² (+ MAPE) on validation and test | `metrics.py`, `report.py` |
| 7. Anomalies | Robust, hour-aware residual z-score + event grouping + synthetic sensitivity test | `anomaly.py` |
| 8. Dashboard | Interactive exploration of forecasts, errors and anomalies | `app/streamlit_app.py` |

## Dataset

**PJM East (PJME) hourly energy consumption**, in megawatts, 2002-01-01 → 2018-08-03 (145,366 raw rows).
Originally published by [PJM Interconnection](https://www.pjm.com/markets-and-operations/data-miner) and widely
distributed as the Kaggle dataset *Hourly Energy Consumption*. The code downloads a public GitHub mirror
automatically (`data/raw/PJME_hourly.csv`, SHA-256 of the file used:
`4eb2b16d42bf07ec41ab55cb842191594cb69452725a6d3c0991658a628fde84`).
Please check PJM's terms of use before redistributing the data; this repo does **not** commit the raw file.

**Data-quality findings** (from `results/data_quality.json`):

* the raw file was **not sorted** chronologically;
* **4 duplicate timestamps** (daylight-saving "fall back" hour) → averaged;
* **30 missing hours**, all isolated single-hour gaps (daylight-saving artefacts; longest gap = 1 h) → linearly
  interpolated. Because gaps are single hours, interpolation cannot meaningfully leak information across split boundaries;
* no non-positive readings. Extreme values were **kept** (they are what anomaly detection should find).

## Problem setup & how data leakage is prevented

**Task:** *day-ahead forecasting* – predict demand at hour `T` using only information available at the
forecast origin `T − 24 h`. (Next-hour forecasting is much easier because yesterday's value is almost the answer;
day-ahead is the more realistic grid-planning problem. Change it with `--horizon`.)

| Leakage risk | How it is prevented | Verified by |
|---|---|---|
| Random shuffling lets the model see the future | Chronological split by **target timestamp**: train 2002-01 → 2014-12, validation 2015-01 → 2016-12, test 2017-01 → 2018-08 | `tests/test_splits.py` |
| Lag/rolling features peek past the forecast origin | Only lags ≥ horizon; rolling stats computed on the series shifted by the horizon | `tests/test_features.py` (tampers with future values and asserts features don't change) |
| Scaler fitted on all data | LSTM standardisation uses **training-period** mean/std only | `tests/test_lstm_windows.py` |
| LSTM window overlaps the target | Each window ends exactly at `T − horizon` | `tests/test_lstm_windows.py` |
| Choosing the model on the test set | Early stopping and "best model" selection use the **validation** set only; test is scored once | design (`report.select_best_model`) |
| Models scored on different samples | All models are evaluated on identical target timestamps (shared warm-up) | `features.warmup_hours` |

## Project structure

```
energy-demand-forecasting/
├── energy_forecast/          # importable package (all logic lives here)
│   ├── config.py             # horizon, split dates, hyper-parameters, seeds
│   ├── data.py               # download + cleaning + data-quality report
│   ├── features.py           # leakage-safe feature engineering
│   ├── splits.py             # chronological split with assertions
│   ├── baselines.py          # persistence, seasonal naive, Random Forest, XGBoost
│   ├── lstm.py               # Keras LSTM, windowed dataset, resumable training
│   ├── metrics.py            # MAE, RMSE, R², MAPE
│   ├── anomaly.py            # residual-based detector, event grouping, injection test
│   ├── results.py            # stores predictions so stages can run independently
│   ├── eda.py                # EDA figures
│   ├── report.py             # metrics tables, anomaly outputs, figures
│   └── train.py              # CLI pipeline
├── app/
│   ├── streamlit_app.py      # interactive dashboard
│   └── requirements.txt      # light deps for deploying the dashboard only
├── tests/                    # pytest suite (24 tests)
├── notebooks/colab_run.ipynb # one-click Google Colab runner
├── results/                  # metrics, predictions, anomaly outputs (generated, committed)
├── reports/figures/          # PNG figures used below (generated, committed)
├── docs/                     # dashboard screenshots
├── requirements.txt  requirements-dev.txt  pytest.ini  .gitignore
```

## Quick start (local)

Requires **Python 3.10 – 3.12**.

```bash
git clone https://github.com/sabrina-Riya/energy-demand-forecasting.git
cd energy-demand-forecasting

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # CPU-only machine? you may use `tensorflow-cpu` instead of `tensorflow`

python -m energy_forecast.eda        # 1. downloads the data, writes EDA figures
python -m energy_forecast.train      # 2. trains & evaluates all models              (see timing below)
streamlit run app/streamlit_app.py   # 3. opens the dashboard at http://localhost:8501
```

**Timing:** on the 1-core CPU sandbox used to build this project, Random Forest took ≈ 1 min, XGBoost ≈ 3 s, and the LSTM
≈ 82 s per epoch (13 epochs before early stopping ≈ 18 min). A modern laptop or a Colab GPU is faster.

Useful commands:

```bash
python -m energy_forecast.train --quick                 # ~35 s smoke test, writes to results_quick/ (never overwrites real results)
python -m energy_forecast.train --models xgboost        # retrain only XGBoost
python -m energy_forecast.train --models lstm --lstm-time-budget 600   # LSTM in resumable chunks; re-run to continue
python -m energy_forecast.train --models lstm --no-resume              # discard the checkpoint and retrain the LSTM
python -m energy_forecast.train --horizon 1             # next-hour forecasting instead of day-ahead
python -m energy_forecast.report                        # regenerate tables/figures from saved predictions
python -m pytest -q                                     # run the tests (pip install -r requirements-dev.txt)
```

## Running on Google Colab

1. Push this repository to GitHub, then open `notebooks/colab_run.ipynb` in Colab (or click the badge at the top after
   replacing `sabrina-Riya`).
2. `Runtime ▸ Change runtime type ▸ T4 GPU` (optional, speeds up the LSTM).
3. `Runtime ▸ Run all`. The notebook clones the repo, installs dependencies, runs EDA + training, shows the figures and
   offers a zip of the results to download. The notebook was written to follow the commands above, but I could not execute
   Colab itself while building this project – if a cell fails, open an issue.

## Methodology

**Features (25 total, tabular models).** Calendar of the *target* hour (hour, weekday, month, day-of-year, weekend and
US-federal-holiday flags, sine/cosine encodings) · demand lags (24, 25, 26, 27, 30, 36, 48, 72, 168, 336 h before the
target) · rolling mean/std of the last 24 h and mean of the last 168 h *as of the forecast origin*.

**Models.**

| Model | Role | Notes |
|---|---|---|
| Persistence | Reference | Predict demand at the forecast origin (value 24 h ago) |
| Seasonal naive | Reference | Predict demand at the same hour one week earlier |
| Random Forest | Baseline | 150 trees, `min_samples_leaf=5`, `max_features=0.5`, 50 % row subsample per tree |
| XGBoost | Baseline | `lr=0.05`, `max_depth=6`, early stopping on validation (best iteration: 142) |
| LSTM | Deep model | Input: previous 168 h (scaled demand + calendar signals) → LSTM(64) → merged with a small network over the *target-hour* calendar → Dense(64) → output. Adam, MSE loss, early stopping + LR decay on validation loss |

The naive baselines matter: a model is only useful if it beats them.

**Metrics.** MAE and RMSE (in MW) and R². MAPE is added for interpretability.

## Results

All numbers: **test set** (2017-01-01 → 2018-08-03, 13,897 hours), 24-hour-ahead forecasts, single run, seed 42.
Source: `results/metrics_test.csv`.

| Model | MAE (MW) | RMSE (MW) | R² | MAPE % |
|---|---:|---:|---:|---:|
| **LSTM** (168 h window) | **1808.5** | **2412.8** | **0.845** | **5.73** |
| XGBoost | 1882.5 | 2510.0 | 0.832 | 5.98 |
| Random Forest | 1873.6 | 2519.0 | 0.831 | 5.95 |
| Persistence | 2300.1 | 3134.2 | 0.738 | 7.32 |
| Seasonal naive | 3511.2 | 4794.0 | 0.387 | 10.99 |

Validation-set metrics (used for model selection; `results/metrics_validation.csv`): LSTM RMSE 2215.1,
Random Forest 2247.8, XGBoost 2272.4, persistence 2936.0, seasonal naive 4524.1.

![Metrics comparison](reports/figures/metrics_comparison.png)

**How to read this honestly**

* All three ML models clearly beat both naive baselines (RMSE ≈ 20–23 % lower than persistence).
* The LSTM is ≈ 4 % better than XGBoost on RMSE and had the best validation score. This is **one run with one seed and no
  significance test**; the gap is small and may not survive repeated runs with different seeds. The two tree models are
  essentially tied (RMSE differs by well under 1 %).
* An R² around 0.84 is modest because **the dataset contains no weather data**, the main driver of demand (see the
  winter week below, where all models miss cold-snap level shifts).
* The LSTM stopped after 13 epochs; the best epoch (8) was restored. Training/validation curves:
  `reports/figures/lstm_training_curve.png`.

### Actual vs predicted demand

Two fixed 14-day windows chosen by rule (start of the test set; first July in the test set) – **not cherry-picked**:

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

The models capture the daily and weekly shape well, but systematically miss weather-driven level changes
(e.g. 5–10 Jan 2017).

### More figures

| | |
|---|---|
| ![Error by hour](reports/figures/error_by_hour.png) | ![XGBoost features](reports/figures/feature_importance_xgboost.png) |
| ![Seasonality](reports/figures/eda_seasonality_trend.png) | ![Profile](reports/figures/eda_daily_weekly_profile.png) |

(Also in `reports/figures/`: `eda_overview_split.png`, `eda_distribution_autocorrelation.png`,
`feature_importance_random_forest.png`, `lstm_training_curve.png`.)

## Anomaly detection

**Idea.** A good forecaster explains normal demand, so when actual demand deviates from the forecast by much more than
usual, something unusual is happening (extreme weather, outage, holiday effect, metering problem).

**Method** (`energy_forecast/anomaly.py`):
1. compute residuals (`actual − predicted`) on the **validation** period;
2. for each hour of day, learn a robust centre (median) and scale (1.4826 × MAD) – errors are larger at peak hours,
   so one global threshold would be unfair;
3. score test residuals with a robust z-score and flag `|z| > 4` (adjustable in the dashboard);
4. merge consecutive flagged hours into **events**.

**Output** (model = LSTM, the best by validation RMSE; `results/summary.json`):
**180 flagged hours in 39 events on the test set (1.30 % of hours)**, versus a 1.28 % flag rate on validation – the
flag rate is consistent across periods, as expected if the baseline was fitted sensibly.

![Anomalies](reports/figures/anomalies_test.png)

**Sensitivity check (synthetic, not real labels).** The dataset has **no ground-truth anomaly labels**, so real
precision/recall cannot be reported. As a sanity check, ±X % changes were injected into 500 random, not-already-flagged test
hours (`results/anomaly_injection_test.csv`):

| Injected deviation | ±5 % | ±10 % | ±20 % | ±30 % |
|---|---:|---:|---:|---:|
| Detection rate | 1.2 % | 6.4 % | 36.6 % | 84.6 % |

**Interpretation:** the detector reliably finds *large* departures (≈ 30 % or more) but is blind to small ones, because the
forecast itself is typically 6–7 % off. A better forecaster (e.g. with weather inputs) would make the detector more sensitive.
Detected events are *candidates for inspection*, not confirmed faults.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Tabs: **Forecast** (model + date-range selectors, metrics for the selected window) · **Model comparison** (full test
and validation metrics, bar charts, feature importance) · **Error analysis** (error by hour/month, residual histogram) ·
**Anomalies** (model selector, **threshold slider**, hour-aware toggle, event table, sensitivity test) · **Data**
(history with split shading, load profiles, data-quality report) · **About**.

| Model comparison | Anomalies |
|---|---|
| ![](docs/dashboard_comparison.png) | ![](docs/dashboard_anomalies.png) |

The dashboard only *reads* the files in `results/` – it needs no TensorFlow and does not retrain anything.

**Deploying it for free (Streamlit Community Cloud):** commit `results/`, `data/processed/` and `app/` to GitHub, then on
[share.streamlit.io](https://share.streamlit.io) create an app with main file `app/streamlit_app.py`. Use `app/requirements.txt`
(light dependencies) as the dependency file in Advanced settings so the heavy ML libraries are not installed.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 24 tests
```

Covers: chronological split guarantees · **no future information in features** · LSTM window alignment and train-only
scaling · cleaning of unsorted/duplicate/missing data · metric correctness · anomaly detection, event merging and the
injection test · a headless smoke test of the Streamlit app (including moving the threshold slider).

## Limitations & honest caveats

* **No weather or calendar-event data.** Temperature is the strongest demand driver; its absence caps accuracy (R² ≈ 0.84).
* **Single run, single seed, single region.** Differences of a few percent between models are not statistically
  established. Repeat with several seeds before claiming a winner.
* **No hyper-parameter search.** Settings are sensible defaults, not tuned optima.
* **Anomaly detection is unlabelled.** Only a synthetic sensitivity check is available; flagged events are not verified faults.
  Injected anomalies in the *input history* (which would also distort later forecasts) are not modelled.
* **Data is from 2002–2018** and reflects that era's grid.
* Validation is used for early stopping and model selection, which makes validation scores slightly optimistic; the test set
  was never used for either.
* LSTM results may differ slightly across hardware / TensorFlow versions.

## Future work

Add temperature/weather features and compare gain; multi-seed experiments with confidence intervals; walk-forward
(rolling-origin) cross-validation; prediction intervals (quantile regression); GRU/BiLSTM/Temporal Fusion Transformer
comparison; a second anomaly method (Isolation Forest, STL decomposition) evaluated on labelled events; hyper-parameter search
with Optuna; model serving via FastAPI.

## Reproducibility notes

* Seeds are fixed (`seed=42` in `config.py`); tree models are deterministic given the same library versions, LSTM results can
  vary slightly across hardware.
* Experiment settings are saved to `results/run_config.json`; changing the horizon, split dates or LSTM window automatically
  invalidates stale predictions.
* The LSTM checkpoints every epoch under `models/` (git-ignored) and can be resumed.
* The LSTM uses Keras 3 on TensorFlow (`tensorflow>=2.16`).

## Acknowledgements

Data: PJM Interconnection (via the public *Hourly Energy Consumption* dataset). Built with scikit-learn, XGBoost,
TensorFlow/Keras, pandas, Plotly and Streamlit.
