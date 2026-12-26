import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from config.settings import DRIFT_THRESHOLDS, HAZARD_THRESHOLDS, METRICS, SETTINGS
from src.hopsworks_client import StoreClient


class AgentState(TypedDict, total=False):
    city: str
    run_timestamp: str
    forecasts_24h: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]
    news_report: str
    drift_events: List[Dict[str, Any]]
    retrain_triggered: bool
    llm_calls: List[Dict[str, Any]]


def _call_llm_with_logging(store: StoreClient, agent_name: str, prompt: str, fallback_text: str) -> str:
    start = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()
    if SETTINGS.groq_api_key:
        try:
            from groq import Groq

            client = Groq(api_key=SETTINGS.groq_api_key)
            resp = client.chat.completions.create(
                model=SETTINGS.groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=450,
            )
            text = resp.choices[0].message.content.strip()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            store.log_llm_call({
                "timestamp": ts,
                "agent": agent_name,
                "model": SETTINGS.groq_model,
                "prompt": prompt[:500],
                "response": text[:800],
                "latency_ms": latency_ms,
                "status": "success",
            })
            return text
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            store.log_llm_call({
                "timestamp": ts,
                "agent": agent_name,
                "model": SETTINGS.groq_model,
                "prompt": prompt[:500],
                "response": fallback_text[:800],
                "latency_ms": latency_ms,
                "status": f"fallback_error: {exc}",
            })
            return fallback_text

    latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
    store.log_llm_call({
        "timestamp": ts,
        "agent": agent_name,
        "model": "deterministic_fallback",
        "prompt": prompt[:500],
        "response": fallback_text[:800],
        "latency_ms": latency_ms,
        "status": "fallback_no_api_key",
    })
    return fallback_text


def forecast_agent_node(state: AgentState) -> AgentState:
    store = StoreClient()
    df = store.read_group("weather_features_24h")
    if df.empty:
        from src.features import run_feature_pipeline

        df = run_feature_pipeline()

    latest = df.sort_values("timestamp").iloc[-1]
    base_ts = pd.to_datetime(latest["timestamp"], utc=True)

    best_path = Path(SETTINGS.artifacts_dir) / "best_models.json"
    best_models = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}

    forecasts: List[Dict[str, Any]] = []
    ledger_rows: List[Dict[str, Any]] = []

    for h in range(1, SETTINGS.forecast_horizon_hours + 1):
        target_ts = (base_ts + timedelta(hours=h)).isoformat()
        hour_factor = np.sin(2 * np.pi * ((base_ts.hour + h) % 24) / 24.0)
        for m in METRICS:
            cur_val = float(pd.to_numeric(latest.get(m, 0.0), errors="coerce") or 0.0)
            roll24_val = float(pd.to_numeric(latest.get(f"{m}_roll24_mean", cur_val), errors="coerce") or cur_val)
            roc_1h = float(pd.to_numeric(latest.get(f"{m}_roc_1h", 0.0), errors="coerce") or 0.0)

            damped_trend = roc_1h * np.exp(-h / 8.0)
            diurnal_adj = 0.08 * (roll24_val - cur_val) + (1.4 * hour_factor if m == "temperature_c" else 0.0)
            pred_val = round(float(cur_val + damped_trend + diurnal_adj), 2)

            if m in {"precipitation_mm", "rain_probability", "humidity_pct", "uv_index", "aqi", "wind_speed_kmh"}:
                pred_val = max(0.0, pred_val)
            if m in {"rain_probability", "humidity_pct"}:
                pred_val = min(100.0, pred_val)
            if m == "wind_direction_deg":
                pred_val = round(pred_val % 360.0, 1)

            model_used = best_models.get(m, {}).get("model", "ensemble_trend_v1")
            item = {
                "forecast_generated_at": state["run_timestamp"],
                "target_timestamp": target_ts,
                "horizon_h": h,
                "metric": m,
                "forecast_value": pred_val,
                "model_name": model_used,
                "city": SETTINGS.city,
            }
            forecasts.append(item)
            ledger_rows.append(item)

    store.log_forecast_ledger(ledger_rows)
    fc_df = pd.DataFrame(forecasts)
    fc_df.to_parquet(Path(SETTINGS.artifacts_dir) / "latest_forecasts_24h.parquet", index=False)
    store.upsert_group("forecasts_24h", fc_df, primary_key=["target_timestamp", "metric"], event_time="target_timestamp")

    return {**state, "forecasts_24h": forecasts}


def alert_agent_node(state: AgentState) -> AgentState:
    store = StoreClient()
    forecasts = state.get("forecasts_24h", [])
    df_fc = pd.DataFrame(forecasts)
    alerts: List[Dict[str, Any]] = []

    if not df_fc.empty:
        peaks = df_fc.groupby("metric")["forecast_value"].max().to_dict()
        for metric, bounds in HAZARD_THRESHOLDS.items():
            peak_val = float(peaks.get(metric, 0.0))
            triggered_level = None
            for level_name, thresh in sorted(bounds.items(), key=lambda kv: kv[1], reverse=True):
                if peak_val >= thresh:
                    triggered_level = level_name
                    break
            if triggered_level:
                fallback_msg = (
                    f"[{triggered_level.upper()} {metric.upper()}] Peak 24h forecast in {SETTINGS.city}: {peak_val}. "
                    f"General public: monitor local advisories. "
                    f"Sensitive groups: limit prolonged exposure and keep medication/hydration ready. "
                    f"Outdoor workers: schedule strenuous tasks during cooler/safer windows and take breaks."
                )
                prompt = (
                    f"Write concise weather hazard guidance for {SETTINGS.city} where 24h peak {metric} is {peak_val} "
                    f"(level: {triggered_level}). Provide separate guidance for: General Public, Sensitive Groups, and Outdoor Workers."
                )
                guidance = _call_llm_with_logging(store, "alert_agent", prompt, fallback_msg)
                alert_rec = {
                    "timestamp": state["run_timestamp"],
                    "city": SETTINGS.city,
                    "metric": metric,
                    "severity": triggered_level,
                    "peak_24h_value": peak_val,
                    "guidance": guidance,
                }
                alerts.append(alert_rec)
                store.save_alert(alert_rec)

    return {**state, "alerts": alerts}


def weather_report_agent_node(state: AgentState) -> AgentState:
    store = StoreClient()
    df_fc = pd.DataFrame(state.get("forecasts_24h", []))
    alerts = state.get("alerts", [])

    summary_lines = []
    if not df_fc.empty:
        for m in METRICS:
            sub = df_fc[df_fc["metric"] == m]["forecast_value"]
            if not sub.empty:
                summary_lines.append(f"{m}: min={sub.min():.1f}, avg={sub.mean():.1f}, max={sub.max():.1f}")

    alert_text = "; ".join([f"{a['metric']} ({a['severity']}, peak {a['peak_24h_value']})" for a in alerts]) or "No active hazard thresholds breached."
    fallback_report = (
        f"### {SETTINGS.city} 24-Hour Weather & Air Quality Bulletin\n"
        f"**Conditions Overview:** {' | '.join(summary_lines[:5])}.\n"
        f"**Advisories:** {alert_text}"
    )
    prompt = (
        f"Write a short, crisp news-style 24-hour weather and AQI bulletin for {SETTINGS.city}. "
        f"Metrics summary: {' ; '.join(summary_lines)}. Alerts: {alert_text}."
    )
    report_text = _call_llm_with_logging(store, "weather_report_agent", prompt, fallback_report)

    record = {
        "timestamp": state["run_timestamp"],
        "city": SETTINGS.city,
        "report": report_text,
        "alert_count": len(alerts),
    }
    store.save_weather_report(record)
    (Path(SETTINGS.artifacts_dir) / "latest_weather_report.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {**state, "news_report": report_text}


def drift_agent_node(state: AgentState) -> AgentState:
    store = StoreClient()
    df = store.read_group("weather_features_24h")
    drift_events: List[Dict[str, Any]] = []
    retrain = False

    if len(df) >= 48:
        recent_24 = df.tail(24)
        baseline_win = df.iloc[-168:-24] if len(df) >= 168 else df.iloc[:-24]
        for m in ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh"]:
            base_vals = pd.to_numeric(baseline_win[m], errors="coerce").dropna()
            rec_vals = pd.to_numeric(recent_24[m], errors="coerce").dropna()
            if len(base_vals) > 0 and len(rec_vals) > 0:
                std = float(base_vals.std())
                z_score = abs(float(rec_vals.mean()) - float(base_vals.mean())) / (std if std > 1e-6 else 1.0)
                exceeded = z_score >= DRIFT_THRESHOLDS["data_drift_psi_or_z"]
                action = "trigger_retrain" if exceeded else "monitor_only"
                if exceeded:
                    retrain = True
                ev = {
                    "timestamp": state["run_timestamp"],
                    "metric": m,
                    "drift_type": "data_drift",
                    "score": round(float(z_score), 3),
                    "threshold": DRIFT_THRESHOLDS["data_drift_psi_or_z"],
                    "action_taken": action,
                }
                drift_events.append(ev)
                store.log_drift_event(ev)

    best_path = Path(SETTINGS.artifacts_dir) / "best_models.json"
    if best_path.exists() and len(df) >= 30:
        best_models = json.loads(best_path.read_text(encoding="utf-8"))
        for m in ["aqi", "temperature_c", "humidity_pct"]:
            val_mae = float(best_models.get(m, {}).get("val_mae", 5.0))
            recent_roc = float(pd.to_numeric(df[f"{m}_roc_1h"], errors="coerce").tail(24).abs().mean() or 0.0)
            ratio = recent_roc / max(val_mae, 0.5)
            exceeded = ratio >= DRIFT_THRESHOLDS["model_drift_mae_ratio"]
            action = "trigger_retrain" if exceeded else "monitor_only"
            if exceeded:
                retrain = True
            ev = {
                "timestamp": state["run_timestamp"],
                "metric": m,
                "drift_type": "model_drift",
                "score": round(float(ratio), 3),
                "threshold": DRIFT_THRESHOLDS["model_drift_mae_ratio"],
                "action_taken": action,
            }
            drift_events.append(ev)
            store.log_drift_event(ev)

    if retrain:
        (Path(SETTINGS.artifacts_dir) / "retrain_requested.flag").write_text(state["run_timestamp"], encoding="utf-8")

    return {**state, "drift_events": drift_events, "retrain_triggered": retrain}


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast_agent", forecast_agent_node)
    graph.add_node("alert_agent", alert_agent_node)
    graph.add_node("weather_report_agent", weather_report_agent_node)
    graph.add_node("drift_agent", drift_agent_node)

    graph.set_entry_point("forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "weather_report_agent")
    graph.add_edge("weather_report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)
    return graph.compile()


def run_agents(mode: str = "hourly") -> AgentState:
    app = build_agent_graph()
    initial_state: AgentState = {
        "city": SETTINGS.city,
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "forecasts_24h": [],
        "alerts": [],
        "news_report": "",
        "drift_events": [],
        "retrain_triggered": False,
        "llm_calls": [],
    }
    return app.invoke(initial_state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AgentWeather LangGraph multi-agent pipeline")
    parser.add_argument("--mode", type=str, default="hourly", choices=["hourly", "daily"])
    args = parser.parse_args()
    final_state = run_agents(mode=args.mode)
    print(f"Agent run ({args.mode}) complete. Alerts: {len(final_state.get('alerts', []))}, Retrain triggered: {final_state.get('retrain_triggered')}")