"""
common/dataset.py - Building the unified hourly dataset
=======================================================
Part: data collection and preparation (BENZETTA Sami)

Combines:
  - EPA pollution (near-road station 27-053-0962, same corridor as the traffic counter)
  - real I-94 traffic                -> linear_regression/traffic_data.py
  - time features                    -> lstm/time_series.py
  - rolling means, risk classes and
    next-24-hour targets             -> logistic_regression/risk_classes.py
"""
from __future__ import annotations

import pandas as pd

import config
from common.cleaning import epa_to_hourly, fill_short_gaps
from common.loading import load_epa, load_traffic
from linear_regression.traffic_data import traffic_to_hourly
from logistic_regression.risk_classes import add_risk_labels
from lstm.time_series import add_time_features


def build_dataset(pm25_raw: pd.DataFrame, no2_raw: pd.DataFrame, traffic_raw: pd.DataFrame,
                  site: str = config.STUDY_SITE) -> pd.DataFrame:
    pm = epa_to_hourly(pm25_raw, site, "pm25")
    no2 = epa_to_hourly(no2_raw, site, "no2")
    tr = traffic_to_hourly(traffic_raw)
    start = max(pm.index.min(), no2.index.min(), tr.index.min())
    end = min(pm.index.max(), no2.index.max(), tr.index.max())
    grid = pd.date_range(start, end, freq="h")
    df = pd.concat([pm.reindex(grid), no2.reindex(grid), tr.reindex(grid)], axis=1)
    df.index.name = "datetime"
    df = fill_short_gaps(df, ["pm25", "no2", "traffic_volume", "temp_c", "rain_1h", "snow_1h", "clouds_all"], limit=3)
    df["is_holiday"] = df["is_holiday"].ffill(limit=3)
    df["traffic_k"] = df["traffic_volume"] / 1000.0      # thousands of vehicles per hour
    return add_risk_labels(add_time_features(df))


def load_full_dataset() -> pd.DataFrame:
    return build_dataset(load_epa(config.EPA_PM25_FILE), load_epa(config.EPA_NO2_FILE),
                         load_traffic(config.TRAFFIC_FILE))
