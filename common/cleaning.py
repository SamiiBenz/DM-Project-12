"""
common/cleaning.py - Generic cleaning of hourly series
======================================================
Part: data collection and preparation (BENZETTA Sami)

Cleaning that is specific to one technique lives in that technique's folder
(traffic: linear_regression/; time features: lstm/; risk classes: logistic_regression/).
"""
from __future__ import annotations

import pandas as pd


def epa_to_hourly(df: pd.DataFrame, site_id: str, value_name: str) -> pd.Series:
    """Hourly series of one station on a regular grid. Several instruments (POC)
    in the same hour -> mean; negative values (instrument noise around zero) -> 0."""
    s = df[df["site_id"] == site_id].groupby("datetime")["Sample Measurement"].mean()
    s = s.clip(lower=0).rename(value_name)
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))


def fill_short_gaps(df: pd.DataFrame, cols: list[str], limit: int = 3) -> pd.DataFrame:
    """Linear interpolation of gaps of at most `limit` hours only; longer gaps
    stay missing (no data is invented)."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].interpolate(method="time", limit=limit, limit_area="inside")
    return out


def iqr_outliers(s: pd.Series, k: float = 3.0) -> pd.Series:
    """Extreme values (interquartile rule, k = 3): detected but KEPT, because
    they are the peaks we want to forecast."""
    q1, q3 = s.quantile([0.25, 0.75])
    return (s < q1 - k * (q3 - q1)) | (s > q3 + k * (q3 - q1))
