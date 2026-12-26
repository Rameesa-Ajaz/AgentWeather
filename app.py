import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import METRICS, SETTINGS
from src.eda import compute_eda_summary
from src.hopsworks_client import StoreClient

st.set_page_config(page_title=f"AgentWeather — {SETTINGS.city}", layout="wide")
store = StoreClient()

st.title(f"AgentWeather — 24h Weather & AQI Forecasting ({SETTINGS.city})")
st.caption(f"Hopsworks Connected: {store.connected_hopsworks} | Coordinates: {SETTINGS.lat}, {SETTINGS.lon}")

df_features = store.read_group("weather_features_24h")
fc_path = Path(SETTINGS.artifacts_dir) / "latest_forecasts_24h.parquet"
report_path = Path(SETTINGS.artifacts_dir) / "latest_weather_report.json"

tab1, tab2, tab3, tab4 = st.tabs([
    "24h Forecasts & News Report",
    "Agent Activity & Alerts",
    "EDA & SHAP Explanations",
    "Drift, Failures & Model Benchmarks",
])

with tab1:
    if report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        st.markdown(rep.get("report", ""))
    else:
        st.info("Run ingestion, features, and agents to generate the latest 24h bulletin.")

    if fc_path.exists():
        fc_df = pd.read_parquet(fc_path)
        selected_metric = st.selectbox("Select Metric for 24-Hour Trajectory", METRICS, index=0)
        sub = fc_df[fc_df["metric"] == selected_metric].sort_values("horizon_h")
        fig = px.line(sub, x="target_timestamp", y="forecast_value", markers=True, title=f"24-Hour Forecast: {selected_metric}")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(fc_df.pivot(index="target_timestamp", columns="metric", values="forecast_value").reset_index(), use_container_width=True)

with tab2:
    st.subheader("Active Hazard Alerts")
    alerts_df = store.read_log("alerts_log.jsonl", limit=50)
    if not alerts_df.empty:
        for _, row in alerts_df.tail(6).iloc[::-1].iterrows():
            st.warning(f"**{row.get('metric', '').upper()} ({row.get('severity', '')})** — Peak: {row.get('peak_24h_value')}\n\n{row.get('guidance', '')}")
    else:
        st.success("No hazardous threshold breaches in recent forecasts.")

    st.subheader("Agent Call Log (Prompts, Latency, Status)")
    calls_df = store.read_log("agent_call_log.jsonl", limit=100)
    if not calls_df.empty:
        st.dataframe(calls_df, use_container_width=True)
    else:
        st.info("No LLM/agent calls logged yet.")

with tab3:
    eda = compute_eda_summary(df_features)
    st.subheader(f"Exploratory Data Analysis ({eda['row_count']} hourly records)")
    if not eda["summary_stats"].empty:
        st.dataframe(eda["summary_stats"], use_container_width=True)
    if not eda["hourly_profile"].empty:
        st.line_chart(eda["hourly_profile"])

    shap_path = Path(SETTINGS.artifacts_dir) / "shap_explanations.parquet"
    if shap_path.exists():
        st.subheader("SHAP Top Feature Importance (Mean |SHAP|)")
        shap_df = pd.read_parquet(shap_path)
        metric_filter = st.selectbox("Filter SHAP by Metric", METRICS, key="shap_metric")
        s_sub = shap_df[shap_df["metric"] == metric_filter]
        if not s_sub.empty:
            fig_shap = px.bar(s_sub, x="mean_abs_shap", y="feature", orientation="h", title=f"Top Drivers — {metric_filter}")
            st.plotly_chart(fig_shap, use_container_width=True)

with tab4:
    st.subheader("Drift Detection Log")
    drift_df = store.read_log("drift_log.jsonl", limit=100)
    if not drift_df.empty:
        st.dataframe(drift_df, use_container_width=True)

    st.subheader("Failed Agent / Fallback Calls")
    fail_df = store.read_log("agent_failure_log.jsonl", limit=100)
    if not fail_df.empty:
        st.dataframe(fail_df, use_container_width=True)
    else:
        st.caption("No hard exceptions recorded.")

    eval_path = Path(SETTINGS.artifacts_dir) / "model_evaluations.parquet"
    if eval_path.exists():
        st.subheader("Model Benchmarks vs. 24h Naive Baseline")
        st.dataframe(pd.read_parquet(eval_path), use_container_width=True)