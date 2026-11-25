"""
common/loading.py - Loading and checking the datasets
=====================================================
Part: data collection and preparation (BENZETTA Sami)

Each function checks that the expected columns exist before any processing.
  - US EPA Air Quality (AQS)            : hourly PM2.5 and NO2, Minneapolis
  - Air Quality Data in India (Kaggle)  : hourly PM2.5 and NO2, Indian cities
  - Urban Traffic Density (Kaggle)      : reviewed only (fictional cities, no dates)
  - UCI Metro Interstate Traffic Volume : real hourly traffic on the I-94
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EPA_COLUMNS = ["State Code", "County Code", "Site Num", "Parameter Code", "POC",
               "Date Local", "Time Local", "Sample Measurement", "Units of Measure"]
TRAFFIC_COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
                   "weather_main", "weather_description", "date_time", "traffic_volume"]
INDIA_COLUMNS = ["City", "Datetime", "PM2.5", "NO2"]
URBAN_TRAFFIC_COLUMNS = ["City", "Vehicle Type", "Weather", "Day Of Week", "Hour Of Day",
                         "Speed", "Traffic Density"]


def check_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing} (columns found: {list(df.columns)})")


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}. Run: python main.py download")


def load_epa(path: Path) -> pd.DataFrame:
    """Filtered EPA hourly file (Minnesota); adds site_id and datetime
    (local standard time, start of the measured hour)."""
    _require(path)
    df = pd.read_csv(path, dtype={"State Code": str, "County Code": str, "Site Num": str}, low_memory=False)
    check_columns(df, EPA_COLUMNS, path.name)
    df["County Code"] = df["County Code"].str.zfill(3)
    df["Site Num"] = df["Site Num"].str.zfill(4)
    df["site_id"] = "27-" + df["County Code"] + "-" + df["Site Num"]
    df["datetime"] = pd.to_datetime(df["Date Local"] + " " + df["Time Local"])
    return df


def load_traffic(path: Path) -> pd.DataFrame:
    _require(path)
    df = pd.read_csv(path)
    check_columns(df, TRAFFIC_COLUMNS, path.name)
    df["datetime"] = pd.to_datetime(df["date_time"])
    return df


def load_india(path: Path) -> pd.DataFrame:
    _require(path)
    df = pd.read_csv(path, parse_dates=["Datetime"])
    check_columns(df, INDIA_COLUMNS, path.name)
    return df


def load_urban_traffic(path: Path) -> pd.DataFrame:
    _require(path)
    df = pd.read_csv(path)
    check_columns(df, URBAN_TRAFFIC_COLUMNS, path.name)
    return df


def epa_site_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Coverage per station: number of measurements, first and last date, mean."""
    return df.groupby(["site_id", "POC"]).agg(
        n=("Sample Measurement", "size"), start=("datetime", "min"), end=("datetime", "max"),
        mean=("Sample Measurement", "mean")).reset_index().sort_values("n", ascending=False)
