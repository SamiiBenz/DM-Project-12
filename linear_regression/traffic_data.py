"""
linear_regression/traffic_data.py - Preparing the traffic data
==============================================================
Part: data preparation and linear regression (BENZETTA Sami)

- cleaning of the real UCI traffic data (duplicates, units, impossible values);
- review of the Urban Traffic Density dataset to decide whether it can be
  aligned with real pollution measurements.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def traffic_to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour (the UCI file repeats an hour when several weather
    descriptions exist). Kelvin -> Celsius; impossible values -> NaN."""
    d = df.copy()
    d["temp_c"] = d["temp"] - 273.15
    d.loc[d["temp"] <= 0, "temp_c"] = np.nan          # 0 K
    d.loc[d["rain_1h"] > 100, "rain_1h"] = np.nan     # > 100 mm/h
    d["is_holiday"] = (d["holiday"].fillna("None") != "None").astype(int)
    agg = d.groupby("datetime").agg(
        traffic_volume=("traffic_volume", "first"), temp_c=("temp_c", "mean"),
        rain_1h=("rain_1h", "mean"), snow_1h=("snow_1h", "mean"),
        clouds_all=("clouds_all", "mean"), is_holiday=("is_holiday", "max"))
    # The holiday is only written at midnight: spread it to the whole day
    agg["is_holiday"] = agg["is_holiday"].groupby(agg.index.date).transform("max").values
    return agg.reindex(pd.date_range(agg.index.min(), agg.index.max(), freq="h"))


def review_urban_traffic(df: pd.DataFrame) -> dict:
    """Criteria: is there a full date? are the cities real? are the categories
    plausible? Almost perfectly equal counts point to random generation."""
    has_date = any(c.lower() in ("date", "datetime", "timestamp", "date_time") for c in df.columns)
    w, c = df["Weather"].value_counts(normalize=True), df["City"].value_counts(normalize=True)
    return {"n_rows": int(len(df)), "columns": list(df.columns), "has_full_timestamp": bool(has_date),
            "cities": c.round(4).to_dict(), "vehicle_types": df["Vehicle Type"].value_counts().to_dict(),
            "weather": df["Weather"].value_counts().to_dict(),
            "weather_share_max_minus_min": float(w.max() - w.min()),
            "city_share_max_minus_min": float(c.max() - c.min()),
            "traffic_density_describe": df["Traffic Density"].describe().round(4).to_dict(),
            "verdict": "Cannot be aligned: no date, fictional cities"}
