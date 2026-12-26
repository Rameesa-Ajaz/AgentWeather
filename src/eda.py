from typing import Any, Dict

import pandas as pd

from config.settings import METRICS
from src.hopsworks_client import StoreClient


def compute_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {
            "row_count": 0,
            "summary_stats": pd.DataFrame(),
            "missingness_pct": {},
            "hourly_profile": pd.DataFrame(),
            "correlations": pd.DataFrame(),
        }

    numeric_cols = [m for m in METRICS if m in df.columns]
    summary_stats = df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
    missingness_pct = (df[numeric_cols].isna().mean() * 100.0).round(2).to_dict()

    hourly_profile = pd.DataFrame()
    if "hour" in df.columns:
        hourly_profile = df.groupby("hour")[numeric_cols].mean().round(2)

    correlations = df[numeric_cols].corr().round(2)
    return {
        "row_count": len(df),
        "start_ts": str(df["timestamp"].min()) if "timestamp" in df.columns else "",
        "end_ts": str(df["timestamp"].max()) if "timestamp" in df.columns else "",
        "summary_stats": summary_stats,
        "missingness_pct": missingness_pct,
        "hourly_profile": hourly_profile,
        "correlations": correlations,
    }


if __name__ == "__main__":
    store = StoreClient()
    df = store.read_group("weather_features_24h")
    summary = compute_eda_summary(df)
    print("Rows:", summary["row_count"])
    print(summary["summary_stats"])