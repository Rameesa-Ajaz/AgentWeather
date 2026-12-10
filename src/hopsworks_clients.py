import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from config.settings import SETTINGS


class StoreClient:
    """Unified client for Hopsworks Feature Store & Model Registry with local fallback."""

    def __init__(self) -> None:
        self.data_dir = Path(SETTINGS.data_dir)
        self.artifacts_dir = Path(SETTINGS.artifacts_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.fs = None
        self.mr = None
        self.connected_hopsworks = False

        if SETTINGS.use_hopsworks and SETTINGS.hopsworks_api_key:
            try:
                import hopsworks

                project = hopsworks.login(
                    api_key_value=SETTINGS.hopsworks_api_key,
                    project=SETTINGS.hopsworks_project or None,
                    host=SETTINGS.hopsworks_host,
                )
                self.fs = project.get_feature_store()
                self.mr = project.get_model_registry()
                self.connected_hopsworks = True
            except Exception as exc:
                self._append_log("system_errors.jsonl", {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "component": "hopsworks_connect",
                    "error": str(exc),
                })

    def _local_path(self, name: str) -> Path:
        return self.data_dir / f"{name}.parquet"

    def _append_log(self, filename: str, record: Dict[str, Any]) -> None:
        path = self.artifacts_dir / filename
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def read_log(self, filename: str, limit: int = 200) -> pd.DataFrame:
        path = self.artifacts_dir / filename
        if not path.exists():
            return pd.DataFrame()
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).tail(limit).reset_index(drop=True)

    def upsert_group(self, group_name: str, df: pd.DataFrame, primary_key: list, event_time: str = "timestamp") -> None:
        if df.empty:
            return
        df = df.copy()
        df[event_time] = pd.to_datetime(df[event_time], utc=True)
        path = self._local_path(group_name)
        if path.exists():
            existing = pd.read_parquet(path)
            existing[event_time] = pd.to_datetime(existing[event_time], utc=True)
            combined = pd.concat([existing, df], ignore_index=True)
            combined = combined.sort_values(event_time).drop_duplicates(subset=primary_key, keep="last").reset_index(drop=True)
        else:
            combined = df.sort_values(event_time).drop_duplicates(subset=primary_key, keep="last").reset_index(drop=True)
        combined.to_parquet(path, index=False)

        if self.connected_hopsworks and self.fs is not None:
            try:
                fg = self.fs.get_or_create_feature_group(
                    name=group_name,
                    version=1,
                    primary_key=primary_key,
                    event_time=event_time,
                    description=f"AgentWeather {group_name} for {SETTINGS.city}",
                )
                fg.insert(combined, write_options={"wait_for_job": False})
            except Exception as exc:
                self._append_log("system_errors.jsonl", {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "component": f"hopsworks_upsert:{group_name}",
                    "error": str(exc),
                })

    def read_group(self, group_name: str) -> pd.DataFrame:
        path = self._local_path(group_name)
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_parquet(path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    def log_forecast_ledger(self, rows: list) -> None:
        for r in rows:
            self._append_log("forecast_ledger.jsonl", r)

    def log_llm_call(self, record: Dict[str, Any]) -> None:
        self._append_log("agent_call_log.jsonl", record)
        if record.get("status") != "success":
            self._append_log("agent_failure_log.jsonl", record)

    def log_drift_event(self, record: Dict[str, Any]) -> None:
        self._append_log("drift_log.jsonl", record)

    def save_alert(self, record: Dict[str, Any]) -> None:
        self._append_log("alerts_log.jsonl", record)

    def save_weather_report(self, record: Dict[str, Any]) -> None:
        self._append_log("weather_reports.jsonl", record)

    def register_model_metadata(self, model_name: str, metric: str, val_mae: float, val_rmse: float, val_r2: float, promoted: bool, local_model_path: str) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_name": model_name,
            "metric": metric,
            "val_mae": round(float(val_mae), 4),
            "val_rmse": round(float(val_rmse), 4),
            "val_r2": round(float(val_r2), 4),
            "promoted": bool(promoted),
            "local_model_path": local_model_path,
        }
        self._append_log("model_registry_log.jsonl", record)

        if self.connected_hopsworks and self.mr is not None and promoted:
            try:
                model_dir = Path(local_model_path).parent
                hw_model = self.mr.python.create_model(
                    name=f"agentweather_{metric}_{model_name}",
                    version=int(datetime.now(timezone.utc).timestamp()),
                    metrics={"val_mae": float(val_mae), "val_rmse": float(val_rmse), "val_r2": float(val_r2)},
                    description=f"AgentWeather {model_name} for {metric} in {SETTINGS.city}",
                )
                hw_model.save(str(model_dir))
            except Exception as exc:
                self._append_log("system_errors.jsonl", {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "component": "hopsworks_model_register",
                    "error": str(exc),
                })

    def get_latest_registry_summary(self) -> pd.DataFrame:
        return self.read_log("model_registry_log.jsonl", limit=500)