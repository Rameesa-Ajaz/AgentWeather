import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Project root se .env file load karein (agar mojood ho)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    city: str = os.getenv("CITY_NAME", "Multan")
    country: str = os.getenv("COUNTRY_CODE", "PK")
    lat: float = float(os.getenv("LATITUDE", "30.1575"))
    lon: float = float(os.getenv("LONGITUDE", "71.5249"))
    timezone: str = os.getenv("TIMEZONE", "Asia/Karachi")
    forecast_horizon_hours: int = 24

    # APIs
    openweather_api_key: str = os.getenv("OPENWEATHER_API_KEY", "")
    aqicn_token: str = os.getenv("AQICN_TOKEN", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    # Hopsworks
    hopsworks_api_key: str = os.getenv("HOPSWORKS_API_KEY", "")
    hopsworks_project: str = os.getenv("HOPSWORKS_PROJECT", "")
    hopsworks_host: str = os.getenv("HOPSWORKS_HOST", "c.app.hopsworks.ai")
    use_hopsworks: bool = os.getenv("USE_HOPSWORKS", "false").lower() == "true"

    # Paths
    data_dir: str = os.getenv("DATA_DIR", "data")
    artifacts_dir: str = os.getenv("ARTIFACTS_DIR", "artifacts")

    # Source priority for fusion
    source_priority: List[str] = field(
        default_factory=lambda: ["openweather", "aqicn", "synthetic_fallback"]
    )


METRICS: List[str] = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_kmh",
    "wind_direction_deg",
]

HAZARD_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "aqi": {"unhealthy": 150.0, "hazardous": 200.0},
    "temperature_c": {"high": 40.0, "extreme": 45.0},
    "precipitation_mm": {"heavy": 15.0},
    "rain_probability": {"high": 75.0},
    "humidity_pct": {"high": 85.0},
    "uv_index": {"high": 8.0, "extreme": 11.0},
    "wind_speed_kmh": {"strong": 35.0, "severe": 55.0},
    "wind_direction_deg": {},
}

DRIFT_THRESHOLDS: Dict[str, float] = {
    "data_drift_psi_or_z": 1.5,
    "model_drift_mae_ratio": 1.35,
}

SETTINGS = Settings()