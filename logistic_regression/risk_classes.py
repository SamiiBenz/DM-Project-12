"""
logistic_regression/risk_classes.py - Classification data and pollution categories
==================================================================================
Part: logistic regression and health alerts (HASSINE Imane)

Categories, always computed over a 24-hour block (see config.py):
  0 Low      : mean PM2.5 <= 9.0 ug/m3 AND max hourly NO2 <= 53 ppb  -> EPA AQI "Good" (2024)
  1 Moderate : between Low and High                                 -> EPA AQI "Moderate"
  2 High     : mean PM2.5 > 15 ug/m3 (WHO 2021) OR max hourly NO2 > 100 ppb (EPA AQI "USG")
With only the EPA "USG" category for PM2.5 (> 35.4), the high class would count
very few hours in five years in Minneapolis: it could be neither learned nor evaluated.

Two labels per hour t:
  risk        : category of the LAST 24 hours (t-23 .. t)      -> what is observed now
  risk_next24 : category of the NEXT 24 hours (t+1 .. t+24)    -> what the alert must predict
The two blocks do not overlap, so the alert is a real forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _forward(s: pd.Series, how: str) -> pd.Series:
    """Statistic of the 24 hours starting at each row (row r .. r+23)."""
    r = s.iloc[::-1].rolling(config.FORECAST_HOURS, min_periods=18)
    return (r.mean() if how == "mean" else r.max()).iloc[::-1]


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling statistics over the PAST only (window ending at t)."""
    out = df.copy()
    out["pm25_24h"] = out["pm25"].rolling(24, min_periods=18).mean()
    out["no2_24hmax"] = out["no2"].rolling(24, min_periods=18).max()
    out["no2_3h"] = out["no2"].rolling(3, min_periods=2).mean()
    return out


def add_forward_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Future 24-hour statistics starting at each row. At the target row t+1
    they describe the block t+1 .. t+24 (used as LSTM targets)."""
    out = df.copy()
    out["pm25_fwd24"] = _forward(out["pm25"], "mean")
    out["no2_fwd24max"] = _forward(out["no2"], "max")
    return out


def risk_class(pm25_mean: float, no2_max: float) -> int:
    """0 Low, 1 Moderate, 2 High; -1 if a value is missing."""
    if pm25_mean is None or no2_max is None or np.isnan(pm25_mean) or np.isnan(no2_max):
        return -1
    if pm25_mean > config.WHO_PM25_24H or no2_max > config.AQI_NO2_BREAKPOINTS[2]:
        return 2
    if pm25_mean > config.AQI_PM25_BREAKPOINTS[1] or no2_max > config.AQI_NO2_BREAKPOINTS[1]:
        return 1
    return 0


def risk_class_array(pm25_mean, no2_max) -> np.ndarray:
    pm, no2 = np.asarray(pm25_mean, float), np.asarray(no2_max, float)
    out = np.where((pm > config.WHO_PM25_24H) | (no2 > config.AQI_NO2_BREAKPOINTS[2]), 2,
                   np.where((pm > config.AQI_PM25_BREAKPOINTS[1]) | (no2 > config.AQI_NO2_BREAKPOINTS[1]), 1, 0))
    out[np.isnan(pm) | np.isnan(no2)] = -1
    return out


def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = add_forward_targets(add_rolling_features(df))
    out["risk"] = risk_class_array(out["pm25_24h"], out["no2_24hmax"])
    fwd = pd.Series(risk_class_array(out["pm25_fwd24"], out["no2_fwd24max"]), index=out.index)
    out["risk_next24"] = fwd.shift(-1)          # target: category of t+1 .. t+24
    return out
