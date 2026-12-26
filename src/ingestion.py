import argparse
import math
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests

from config.settings import METRICS, SETTINGS
from src.hopsworks_client import StoreClient


def _fetch_openweather(ts_utc: datetime) -> Optional[Dict[str, float]]:
    if not SETTINGS.openweather_api_key:
        return None
    try:
        weather_url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?lat={SETTINGS.lat}&lon={SETTINGS.lon}&appid={SETTINGS.openweather_api_key}&units=metric"
        )
        poll_url = (
            f"https://api.openweathermap.org/data/2.5/air_pollution"
            f"?lat={SETTINGS.lat}&lon={SETTINGS.lon}&appid={SETTINGS.openweather_api_key}"
        )
        w_resp = requests.get(weather_url, timeout=10).json()
        p_resp = requests.get(poll_url, timeout=10).json()
        main = w_resp.get("main", {})
        wind = w_resp.get("wind", {})
        rain = w_resp.get("rain", {})
        ow_aqi_idx = p_resp.get("list", [{}])[0].get("main", {}).get("aqi", 2)
        aqi_map = {1: 35.0, 2: 75.0, 3: 125.0, 4: 175.0, 5: 250.0}
        precip_mm = float(rain.get("1h", 0.0))
        return {
            "aqi": float(aqi_map.get(ow_aqi_idx, 90.0)),
            "temperature_c": float(main.get("temp", np.nan)),
            "precipitation_mm": precip_mm,
            "rain_probability": float(min(100.0, precip_mm * 25.0 + (15.0 if main.get("humidity", 0) > 80 else 0.0))),
            "humidity_pct": float(main.get("humidity", np.nan)),
            "uv_index": np.nan,
            "wind_speed_kmh": float(wind.get("speed", 0.0)) * 3.6,
            "wind_direction_deg": float(wind.get("deg", np.nan)),
        }
    except Exception:
        return None


def _fetch_aqicn() -> Optional[Dict[str, float]]:
    if not SETTINGS.aqicn_token:
        return None
    try:
        url = f"https://api.waqi.info/feed/geo:{SETTINGS.lat};{SETTINGS.lon}/?token={SETTINGS.aqicn_token}"
        resp = requests.get(url, timeout=10).json()
        if resp.get("status") != "ok":
            return None
        data = resp.get("data", {})
        iaqi = data.get("iaqi", {})
        return {
            "aqi": float(data.get("aqi", np.nan)),
            "temperature_c": float(iaqi.get("t", {}).get("v", np.nan)),
            "humidity_pct": float(iaqi.get("h", {}).get("v", np.nan)),
            "wind_speed_kmh": float(iaqi.get("w", {}).get("v", 0.0)) * 3.6,
        }
    except Exception:
        return None


def _synthetic_city_row(ts_utc: datetime, seed_offset: int = 0) -> Dict[str, float]:
    """Realistic Multan weather & AQI generator used when APIs are unavailable or during backfill."""
    local_hour = (ts_utc.hour + 5) % 24
    day_of_year = ts_utc.timetuple().tm_yday
    rng = np.random.default_rng(abs(hash((ts_utc.strftime("%Y-%m-%d-%H"), seed_offset))) % (2**32))

    seasonal_temp = 27.0 + 11.5 * math.sin(2 * math.pi * (day_of_year - 105) / 365.0)
    diurnal_temp = -5.5 * math.cos(2 * math.pi * (local_hour - 14) / 24.0)
    temp_c = round(seasonal_temp + diurnal_temp + float(rng.normal(0, 1.1)), 2)

    humidity = round(float(np.clip(62.0 - 0.85 * (temp_c - 24.0) + rng.normal(0, 4.5), 18.0, 96.0)), 1)

    monsoon_boost = 18.0 if 180 <= day_of_year <= 255 else 3.0
    rain_prob = round(float(np.clip(monsoon_boost + (humidity - 70.0) * 1.4 + rng.normal(0, 8.0), 0.0, 100.0)), 1)
    precip_mm = round(float(rng.exponential(2.4)) if rain_prob > 72.0 and rng.random() < 0.35 else 0.0, 2)

    if 6 <= local_hour <= 18:
        solar = math.sin(math.pi * (local_hour - 6) / 12.0)
        uv_index = round(float(np.clip(solar * 10.5 + rng.normal(0, 0.5), 0.0, 12.0)), 1)
    else:
        uv_index = 0.0

    seasonal_aqi = 135.0 - 42.0 * math.sin(2 * math.pi * (day_of_year - 105) / 365.0)
    diurnal_aqi = 24.0 * math.cos(2 * math.pi * (local_hour - 7) / 24.0)
    aqi = round(float(np.clip(seasonal_aqi + diurnal_aqi + rng.normal(0, 14.0), 25.0, 320.0)), 1)

    wind_speed = round(float(np.clip(12.0 + 6.0 * math.sin(2 * math.pi * (local_hour - 13) / 24.0) + rng.normal(0, 3.0), 2.0, 48.0)), 1)
    wind_dir = round(float((210.0 + 45.0 * math.cos(2 * math.pi * day_of_year / 30.0) + rng.normal(0, 15.0)) % 360.0), 1)

    return {
        "aqi": aqi,
        "temperature_c": temp_c,
        "precipitation_mm": precip_mm,
        "rain_probability": rain_prob,
        "humidity_pct": humidity,
        "uv_index": uv_index,
        "wind_speed_kmh": wind_speed,
        "wind_direction_deg": wind_dir,
    }


def fuse_and_impute(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Align onto a continuous hourly UTC grid, fuse sources by priority, and apply documented imputation."""
    if raw_df.empty:
        return raw_df

    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    priority_rank = {name: idx for idx, name in enumerate(SETTINGS.source_priority)}
    df["_prio"] = df["source"].map(priority_rank).fillna(99)
    df = df.sort_values(["timestamp", "_prio"]).drop_duplicates(subset=["timestamp"], keep="first")

    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h", tz="UTC")
    grid = pd.DataFrame({"timestamp": full_index})
    merged = grid.merge(df.drop(columns=["_prio"]), on="timestamp", how="left")
    merged["city"] = SETTINGS.city
    merged["source"] = merged["source"].fillna("imputed_gap")

    merged = merged.set_index("timestamp")
    interp_cols = ["aqi", "temperature_c", "humidity_pct", "wind_speed_kmh", "wind_direction_deg"]
    for col in interp_cols:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
            merged[col] = merged[col].interpolate(method="time", limit=3).ffill().bfill()

    for zero_col in ["precipitation_mm", "rain_probability", "uv_index"]:
        if zero_col in merged.columns:
            merged[zero_col] = pd.to_numeric(merged[zero_col], errors="coerce").fillna(0.0)

    merged = merged.reset_index()
    for col in METRICS:
        if col not in merged.columns:
            merged[col] = 0.0
    return merged


def run_ingestion(backfill_days: int = 0, use_synthetic_backfill: bool = True) -> pd.DataFrame:
    store = StoreClient()
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    raw_rows = []

    if backfill_days > 0:
        total_hours = backfill_days * 24
        start_ts = now_utc - timedelta(hours=total_hours)
        for h in range(total_hours + 1):
            ts = start_ts + timedelta(hours=h)
            row = _synthetic_city_row(ts, seed_offset=1) if use_synthetic_backfill else (_fetch_openweather(ts) or _synthetic_city_row(ts, seed_offset=1))
            row["timestamp"] = ts
            row["source"] = "synthetic_backfill" if use_synthetic_backfill else "openweather"
            raw_rows.append(row)

    ow_data = _fetch_openweather(now_utc)
    aq_data = _fetch_aqicn()
    syn_data = _synthetic_city_row(now_utc, seed_offset=2)

    if ow_data is not None:
        combined_live = dict(syn_data)
        combined_live.update({k: v for k, v in ow_data.items() if v is not None and not (isinstance(v, float) and np.isnan(v))})
        if aq_data and aq_data.get("aqi") is not None and not np.isnan(aq_data["aqi"]):
            combined_live["aqi"] = round(0.6 * float(aq_data["aqi"]) + 0.4 * float(combined_live["aqi"]), 1)
        combined_live["timestamp"] = now_utc
        combined_live["source"] = "openweather+aqicn" if aq_data else "openweather"
        raw_rows.append(combined_live)
    elif aq_data is not None:
        combined_live = dict(syn_data)
        combined_live.update({k: v for k, v in aq_data.items() if v is not None and not (isinstance(v, float) and np.isnan(v))})
        combined_live["timestamp"] = now_utc
        combined_live["source"] = "aqicn"
        raw_rows.append(combined_live)
    elif backfill_days == 0:
        syn_data["timestamp"] = now_utc
        syn_data["source"] = "synthetic_fallback"
        raw_rows.append(syn_data)

    raw_df = pd.DataFrame(raw_rows)
    store.upsert_group("raw_weather_observations", raw_df, primary_key=["timestamp"])

    all_raw = store.read_group("raw_weather_observations")
    clean_df = fuse_and_impute(all_raw)
    store.upsert_group("clean_weather_observations", clean_df, primary_key=["timestamp"])
    return clean_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWeather ingestion and backfill pipeline")
    parser.add_argument("--backfill-days", type=int, default=0, help="Number of historical days to backfill")
    parser.add_argument("--live-only-api", action="store_true", help="Attempt real APIs during backfill instead of synthetic")
    args = parser.parse_args()
    df_out = run_ingestion(backfill_days=args.backfill_days, use_synthetic_backfill=not args.live_only_api)
    print(f"Ingestion complete. Clean rows: {len(df_out)}")