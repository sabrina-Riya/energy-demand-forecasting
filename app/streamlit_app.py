"""Interactive dashboard for the Energy Demand Forecasting and Anomaly Detection System.

Run from the repository root:   streamlit run app/streamlit_app.py

The dashboard only READS files produced by `python -m energy_forecast.train`
(predictions, metrics, anomaly outputs); it does not retrain anything.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from energy_forecast.anomaly import ResidualAnomalyDetector, group_events  # noqa: E402
from energy_forecast.config import ML_MODELS, MODEL_LABELS, Config  # noqa: E402
from energy_forecast.metrics import metrics_table  # noqa: E402

st.set_page_config(page_title="Energy Demand Forecasting", page_icon="⚡", layout="wide")
cfg = Config()
COLORS = {"actual": "black", "random_forest": "#2ca02c", "xgboost": "#ff7f0e", "lstm": "#d62728",
          "persistence": "#7f7f7f", "seasonal_naive": "#9467bd"}


# ------------------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False)
def load_predictions():
    read = lambda p: pd.read_csv(p, index_col=0, parse_dates=True)  # noqa: E731
    return read(cfg.results_dir / "predictions_val.csv"), read(cfg.results_dir / "predictions_test.csv")


@st.cache_data(show_spinner=False)
def load_json(name: str):
    path = cfg.results_dir / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_csv(name: str):
    path = cfg.results_dir / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_demand():
    if not cfg.processed_path.exists():
        return None
    return pd.read_csv(cfg.processed_path, index_col=0, parse_dates=True)["demand_mw"]


if not (cfg.results_dir / "predictions_test.csv").exists():
    st.title("⚡ Energy Demand Forecasting")
    st.error("No results found yet. Train the models first:")
    st.code("python -m energy_forecast.train", language="bash")
    st.stop()

val, test = load_predictions()
summary = load_json("summary.json") or {}
models_available = [m for m in MODEL_LABELS if m in test.columns]
label = lambda m: MODEL_LABELS.get(m, m)  # noqa: E731
horizon = summary.get("horizon_hours", cfg.horizon)

# ------------------------------------------------------------------------------------ sidebar
st.sidebar.title("⚡ Controls")
default_models = [m for m in ML_MODELS if m in models_available]
chosen = st.sidebar.multiselect("Models to show", models_available, default=default_models, format_func=label)
d_min, d_max = test.index.min().date(), test.index.max().date()
picked = st.sidebar.date_input("Date range (test period)", value=(d_min, min(d_max, d_min + pd.Timedelta(days=14))),
                               min_value=d_min, max_value=d_max)
start, end = (picked if isinstance(picked, tuple) and len(picked) == 2 else (d_min, d_max))
st.sidebar.caption(f"Forecast horizon: **{horizon} h ahead**. All numbers shown are computed from the saved "
                   "predictions of the training run; nothing is simulated.")

st.title("⚡ Energy Demand Forecasting & Anomaly Detection")
st.caption("PJM East hourly electricity demand · chronological train/validation/test split · day-ahead forecasts")

tab_fc, tab_cmp, tab_err, tab_anom, tab_data, tab_about = st.tabs(
    ["📈 Forecast", "🏁 Model comparison", "🔍 Error analysis", "🚨 Anomalies", "🗂️ Data", "ℹ️ About"])

window = test.loc[str(start): str(end) + " 23:59"]

# ---------------------------------------------------------------------------------- forecast tab
with tab_fc:
    st.subheader("Actual vs predicted demand")
    if window.empty:
        st.warning("No data in the selected range.")
    else:
        fig = go.Figure()
        fig.add_scatter(x=window.index, y=window["actual"], name="Actual", line=dict(color="black", width=2.5))
        for m in chosen:
            fig.add_scatter(x=window.index, y=window[m], name=label(m), line=dict(color=COLORS[m], width=1.4))
        fig.update_layout(height=470, yaxis_title="Demand (MW)", hovermode="x unified",
                          legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        if chosen:
            st.markdown(f"**Metrics for the selected window** ({len(window):,} hours)")
            st.dataframe(metrics_table(window["actual"], {m: window[m] for m in chosen})
                         .rename(index=label).style.format("{:,.3f}"), width="stretch")
            st.caption("Short windows are noisy: use the *Model comparison* tab for the full test-set results.")

# ---------------------------------------------------------------------------- comparison tab
with tab_cmp:
    st.subheader(f"Full test-set results ({test.index.min():%Y-%m-%d} → {test.index.max():%Y-%m-%d})")
    tm = metrics_table(test["actual"], {m: test[m] for m in models_available})
    vm = metrics_table(val["actual"], {m: val[m] for m in models_available})
    st.dataframe(tm.rename(index=label).style.format("{:,.3f}"), width="stretch")
    c1, c2 = st.columns(2)
    for col, metric, note in ((c1, "RMSE", "MW, lower is better"), (c2, "R2", "higher is better")):
        f = go.Figure(go.Bar(x=[label(m).split(" (")[0] for m in tm.index], y=tm[metric],
                             marker_color=[COLORS[m] for m in tm.index]))
        f.update_layout(title=f"Test {metric} ({note})", height=330, margin=dict(l=10, r=10, t=50, b=10))
        col.plotly_chart(f, width="stretch")
    with st.expander("Validation-set metrics (used for model selection)"):
        st.dataframe(vm.rename(index=label).style.format("{:,.3f}"), width="stretch")
    st.info("Single training run with one random seed. Small differences between models (a few %) should not be "
            "over-interpreted without repeating the experiment with several seeds.")
    for name in ("xgboost", "random_forest"):
        imp = load_csv(f"feature_importance_{name}.csv")
        if imp is not None:
            with st.expander(f"{label(name)}: feature importance"):
                top = imp.head(12).iloc[::-1]
                f = go.Figure(go.Bar(x=top["importance"], y=top.iloc[:, 0], orientation="h", marker_color=COLORS[name]))
                f.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(f, width="stretch")

# -------------------------------------------------------------------------------- error tab
with tab_err:
    ml_avail = [m for m in models_available] or models_available
    m = st.selectbox("Model", ml_avail, index=ml_avail.index(summary.get("best_model_by_validation_rmse", ml_avail[0]))
                     if summary.get("best_model_by_validation_rmse") in ml_avail else 0, format_func=label, key="err_model")
    resid = test["actual"] - test[m]
    c1, c2 = st.columns(2)
    by_hour = resid.abs().groupby(test.index.hour).mean()
    f = go.Figure(go.Bar(x=by_hour.index, y=by_hour.values, marker_color=COLORS[m]))
    f.update_layout(title="Mean absolute error by hour of day (MW)", height=340, xaxis_title="Hour")
    c1.plotly_chart(f, width="stretch")
    by_month = resid.abs().groupby(test.index.month).mean()
    f = go.Figure(go.Bar(x=by_month.index, y=by_month.values, marker_color=COLORS[m]))
    f.update_layout(title="Mean absolute error by month (MW)", height=340, xaxis_title="Month")
    c2.plotly_chart(f, width="stretch")
    f = go.Figure(go.Histogram(x=resid, nbinsx=80, marker_color=COLORS[m]))
    f.update_layout(title="Residual distribution (actual − predicted, MW)", height=320)
    st.plotly_chart(f, width="stretch")
    st.caption("Positive residual = demand was higher than forecast. Errors are largest in weather-driven peak hours, "
               "because the dataset contains no temperature information.")

# ----------------------------------------------------------------------------- anomaly tab
with tab_anom:
    st.subheader("Residual-based anomaly detection")
    st.markdown("A point is flagged when its forecast error is unusually large *for that hour of the day*, measured "
                "with a robust z-score fitted on the **validation** residuals. Raise the threshold for fewer, "
                "stronger alerts.")
    best = summary.get("best_model_by_validation_rmse")
    ml_for_anom = [m for m in ML_MODELS if m in models_available]
    a1, a2, a3 = st.columns(3)
    am = a1.selectbox("Forecast model", ml_for_anom, index=ml_for_anom.index(best) if best in ml_for_anom else 0,
                      format_func=label, key="anom_model")
    thr = a2.slider("Threshold |z|", 2.0, 8.0, float(cfg.anomaly_threshold), 0.25)
    per_hour = a3.checkbox("Hour-of-day aware baseline", value=True)
    det = ResidualAnomalyDetector(threshold=thr, by_hour=per_hour).fit(val["actual"] - val[am])
    res = det.detect(test["actual"], test[am])
    events = group_events(res)
    val_rate = det.detect(val["actual"], val[am])["is_anomaly"].mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flagged hours (test)", f"{int(res['is_anomaly'].sum()):,}")
    k2.metric("Anomaly events", f"{len(events):,}")
    k3.metric("Flag rate (test)", f"{res['is_anomaly'].mean():.2%}")
    k4.metric("Flag rate (validation)", f"{val_rate:.2%}")

    view = res.loc[str(start): str(end) + " 23:59"] if st.checkbox("Zoom to the sidebar date range", value=False) else res
    fig = go.Figure()
    fig.add_scatter(x=view.index, y=view["actual"], name="Actual", line=dict(color="#1f77b4", width=1))
    fig.add_scatter(x=view.index, y=view["predicted"], name="Predicted", line=dict(color="#aaaaaa", width=1))
    fl = view[view["is_anomaly"]]
    fig.add_scatter(x=fl.index, y=fl["actual"], mode="markers", name="Flagged", marker=dict(color="red", size=6))
    fig.update_layout(height=440, yaxis_title="Demand (MW)", hovermode="x unified",
                      legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Detected events** (consecutive flagged hours are merged)")
    if events.empty:
        st.write("No anomalies at this threshold.")
    else:
        st.dataframe(events.sort_values("peak_score", key=abs, ascending=False)
                     .style.format({"peak_score": "{:.2f}", "peak_residual_mw": "{:,.0f}"}),
                     width="stretch", hide_index=True)
    inj = load_csv("anomaly_injection_test.csv")
    if inj is not None:
        with st.expander("How sensitive is the detector? (synthetic injection test, default settings)"):
            st.dataframe(inj.style.format({"detection_rate": "{:.1%}"}), hide_index=True)
            st.caption("Synthetic ±X% changes were applied to randomly chosen test hours. This is a sanity check, "
                       "NOT accuracy on real anomalies: the dataset has no anomaly labels. Because the forecast "
                       "itself is off by ~6-7% on average, only large deviations stand out.")

# --------------------------------------------------------------------------------- data tab
with tab_data:
    demand = load_demand()
    q = load_json("data_quality.json")
    if demand is not None:
        st.subheader("Hourly demand history")
        daily = demand.resample("D").mean()
        fig = go.Figure(go.Scatter(x=daily.index, y=daily.values, line=dict(width=1)))
        t_end, v_end = pd.Timestamp(cfg.train_end), pd.Timestamp(cfg.val_end)
        for x0, x1, name, color in ((daily.index.min(), t_end, "train", "green"),
                                    (t_end, v_end, "validation", "orange"),
                                    (v_end, daily.index.max(), "test", "red")):
            fig.add_vrect(x0=x0, x1=x1, fillcolor=color, opacity=0.08, line_width=0,
                          annotation_text=name, annotation_position="top left")
        fig.update_layout(height=360, yaxis_title="Daily mean demand (MW)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        prof = demand.groupby([demand.index.dayofweek, demand.index.hour]).mean().unstack(0)
        prof.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        st.markdown("**Average daily load profile by weekday**")
        st.line_chart(prof)
    else:
        st.info("Processed data not found; run the training pipeline once to create it.")
    if q:
        with st.expander("Data-quality report (what the cleaning step fixed)"):
            st.json(q)

# -------------------------------------------------------------------------------- about tab
with tab_about:
    st.markdown(f"""
**What this is.** A day-ahead ({horizon} h) electricity-demand forecasting pipeline with a residual-based anomaly
detector, built as a portfolio project.

**Models.** Persistence and seasonal-naive reference baselines; Random Forest and XGBoost on engineered lag,
rolling and calendar features; an LSTM on the previous 168 h plus the calendar of the target hour.

**No data leakage.** Chronological split by target timestamp; features only use information available at the
forecast origin; scalers fit on the training period only; the test set is never used to choose a model.

**Known limitations.** No weather data (the main driver of demand); single run / single seed; anomaly detection
has no labelled ground truth; one region (PJM East).

Data: PJM Interconnection hourly load, via a public mirror of the Kaggle *Hourly Energy Consumption* dataset.
""")
