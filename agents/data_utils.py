"""
Shared data helpers for the Project 12 multi-agent system.

Datasets (Kaggle):
  * Air Quality Data in India (2015-2020)  -> data/kaggle_air_quality_india/city_day.csv
  * Urban Traffic Density in Cities        -> data/kaggle_urban_traffic_density/futuristic_city_traffic.csv.gz
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"

AIR_DAY_CSV = DATA_DIR / "kaggle_air_quality_india" / "city_day.csv"
# The traffic file is shipped gzip-compressed (21 MB instead of 100 MB) so it fits on
# GitHub; pandas reads .csv.gz directly. The plain .csv is used if it is present instead.
_TRAFFIC_DIR = DATA_DIR / "kaggle_urban_traffic_density"
TRAFFIC_CSV = (_TRAFFIC_DIR / "futuristic_city_traffic.csv"
               if (_TRAFFIC_DIR / "futuristic_city_traffic.csv").exists()
               else _TRAFFIC_DIR / "futuristic_city_traffic.csv.gz")

# Pollutants used as LSTM inputs (daily mean concentrations)
POLLUTANTS = ["PM2.5", "NO2", "NO", "NOx", "CO", "SO2", "O3"]
TARGETS = ["PM2.5", "NO2"]          # what the forecasting agent predicts
WINDOW = 14                         # days of history fed to the LSTM
HORIZON = 3                         # days ahead predicted (direct multi-horizon)

# Chronological split (no shuffling across time -> no look-ahead leakage)
TRAIN_END = "2018-12-31"
VAL_END = "2019-06-30"              # test = 2019-07-01 .. 2020-07-01

# Indian National AQI breakpoints for 24h PM2.5 (ug/m3)
PM25_BANDS = [
    (30, "Good"), (60, "Satisfactory"), (90, "Moderate"),
    (120, "Poor"), (250, "Very Poor"), (np.inf, "Severe"),
]
POOR_OR_WORSE = {"Poor", "Very Poor", "Severe"}


def pm25_band(value: float) -> str:
    for upper, name in PM25_BANDS:
        if value <= upper:
            return name
    return "Severe"


def load_air_daily(path: Path = AIR_DAY_CSV) -> pd.DataFrame:
    """Load city_day.csv, sort it, and fill short gaps (<=5 days) per city by
    linear interpolation. Longer gaps stay NaN and are skipped later."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    out = []
    for city, g in df.groupby("City", sort=False):
        g = g.set_index("Date").asfreq("D")          # make the calendar continuous
        g["City"] = city
        num = POLLUTANTS + ["PM10", "AQI"]
        g[num] = g[num].interpolate(limit=5, limit_area="inside")
        out.append(g.reset_index())
    df = pd.concat(out, ignore_index=True)
    # Next-day label for the alert agent: is tomorrow's AQI bucket Poor or worse?
    df["AQI_next"] = df.groupby("City")["AQI"].shift(-1)
    df["bucket_next"] = df.groupby("City")["AQI_Bucket"].shift(-1)
    return df


def add_calendar(df: pd.DataFrame, col: str = "Date") -> pd.DataFrame:
    doy = df[col].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def split_of(date: pd.Timestamp) -> str:
    if date <= pd.Timestamp(TRAIN_END):
        return "train"
    if date <= pd.Timestamp(VAL_END):
        return "val"
    return "test"
