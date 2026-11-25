"""
lstm/time_series.py - Preparing the time series
===============================================
Part: LSTM forecasting (BOUCHATAL Zakaria)

- cyclic time features (hour, day of week);
- sliding windows: X = last 24 hours, y = targets at t+1;
- preparation of Delhi (Air Quality Data in India) for the second experiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from common.cleaning import fill_short_gaps
from common.loading import load_india


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclic encoding (sin/cos): 23:00 and 00:00 are neighbours, which an
    integer 0..23 does not express."""
    out = df.copy()
    h, dow = out.index.hour, out.index.dayofweek
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["is_weekend"] = (dow >= 5).astype(int)
    return out


def make_sequences(df: pd.DataFrame, feature_cols: list[str], target_cols: list[str],
                   window: int, horizon: int = 1):
    """COMPLETE windows only (no missing value in X or y).
    Returns X (n, window, n_features), y (n, n_targets) and the target times."""
    feats = df[feature_cols].to_numpy(dtype="float32")
    targs = df[target_cols].to_numpy(dtype="float32")
    valid_feat = ~np.isnan(feats).any(axis=1)
    valid_targ = ~np.isnan(targs).any(axis=1)
    cs = np.concatenate([[0], np.cumsum(valid_feat)])     # cumulative count of valid rows
    X, y, idx = [], [], []
    for end in range(window - 1, len(df) - horizon):
        start = end - window + 1
        if cs[end + 1] - cs[start] == window and valid_targ[end + horizon]:
            X.append(feats[start:end + 1])
            y.append(targs[end + horizon])
            idx.append(df.index[end + horizon])
    if not X:
        return (np.empty((0, window, len(feature_cols)), "float32"),
                np.empty((0, len(target_cols)), "float32"), pd.DatetimeIndex([]))
    return np.stack(X), np.stack(y), pd.DatetimeIndex(idx)


def india_city_hourly(df: pd.DataFrame, city: str) -> pd.DataFrame:
    """Hourly PM2.5 and NO2 of one Indian city on a regular grid."""
    d = df[df["City"] == city].set_index("Datetime").sort_index()
    d = d[~d.index.duplicated()][["PM2.5", "NO2"]].rename(columns={"PM2.5": "pm25", "NO2": "no2"})
    return d.clip(lower=0).reindex(pd.date_range(d.index.min(), d.index.max(), freq="h"))


def build_delhi_dataset(india_raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Delhi: cleaning, time features, saved to data/processed/."""
    if india_raw is None:
        india_raw = load_india(config.INDIA_FILE)
    d = fill_short_gaps(india_city_hourly(india_raw, config.INDIA_CITY), ["pm25", "no2"], limit=3)
    d.index.name = "datetime"
    d = add_time_features(d)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(config.DELHI_FILE)
    return d


def load_delhi_dataset() -> pd.DataFrame:
    if config.DELHI_FILE.exists():
        return pd.read_csv(config.DELHI_FILE, index_col="datetime", parse_dates=True)
    return build_delhi_dataset()


def review_india(df: pd.DataFrame) -> dict:
    """Coverage and quality of PM2.5 / NO2 for each Indian city."""
    cov = df.groupby("City").agg(n=("Datetime", "size"), start=("Datetime", "min"), end=("Datetime", "max"),
                                 pm25_missing=("PM2.5", lambda s: s.isna().mean()),
                                 no2_missing=("NO2", lambda s: s.isna().mean()),
                                 pm25_mean=("PM2.5", "mean")).reset_index().sort_values("n", ascending=False)
    return {"n_rows": int(len(df)), "n_cities": int(df["City"].nunique()),
            "period": [str(df["Datetime"].min()), str(df["Datetime"].max())],
            "has_traffic_column": any("traffic" in c.lower() for c in df.columns),
            "cities": cov.astype(str).to_dict("records")}
