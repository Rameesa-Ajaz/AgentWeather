import numpy as np
import pandas as pd

from config.settings import METRICS, SETTINGS
from src.hopsworks_client import StoreClient


def build_features(clean_df: pd.DataFrame, horizon_hours: int = SETTINGS.forecast_horizon_hours) -> pd.DataFrame:
    """Compute time-based, cyclical, rolling, and rate-of-change features plus 24h-ahead targets."""
    if clean_df.empty:
        return clean_df

    df = clean_df.sort_values("timestamp").reset_index(drop=True).copy()
    ts = pd.to_datetime(df["timestamp"], utc=True)

    df["hour"] = ts.dt.hour
    df["day"] = ts.dt.day
    df["month"] = ts.dt.month
    df["day_of_week"] = ts.dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    for m in METRICS:
        s = pd.to_numeric(df[m], errors="coerce")
        df[f"{m}_roll3_mean"] = s.rolling(3, min_periods=1).mean()
        df[f"{m}_roll6_mean"] = s.rolling(6, min_periods=1).mean()
        df[f"{m}_roll24_mean"] = s.rolling(24, min_periods=1).mean()
        df[f"{m}_roll24_std"] = s.rolling(24, min_periods=1).std().fillna(0.0)
        df[f"{m}_roc_1h"] = s.diff(1).fillna(0.0)
        df[f"{m}_roc_3h"] = s.diff(3).fillna(0.0)
        df[f"{m}_lag24"] = s.shift(horizon_hours)
        df[f"target_{m}"] = s.shift(-horizon_hours)

    df["target_timestamp"] = ts + pd.Timedelta(hours=horizon_hours)
    return df


def run_feature_pipeline() -> pd.DataFrame:
    store = StoreClient()
    clean_df = store.read_group("clean_weather_observations")
    if clean_df.empty:
        from src.ingestion import run_ingestion

        clean_df = run_ingestion(backfill_days=14)
    feat_df = build_features(clean_df)
    store.upsert_group("weather_features_24h", feat_df, primary_key=["timestamp"])
    return feat_df


if __name__ == "__main__":
    out = run_feature_pipeline()
    print(f"Feature pipeline complete. Total rows: {len(out)}, Labeled training rows: {out['target_temperature_c'].notna().sum()}")