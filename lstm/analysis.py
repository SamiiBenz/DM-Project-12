"""
lstm/analysis.py - Analysis of PM2.5 and NO2 concentrations
===========================================================
Part: LSTM forecasting (BOUCHATAL Zakaria)

Distributions, extreme values, seasonality (Minneapolis) and review of the
Air Quality Data in India dataset (Delhi). Called by: python main.py eda
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

import config
from common.cleaning import iqr_outliers
from common.eda import C_NO2, C_PM, C_TR, save
from common.loading import load_india
from common.results import read_json, update_json
from lstm.time_series import build_delhi_dataset, review_india


def analyse(df: pd.DataFrame) -> None:
    S = {"outliers_iqr3": {c: int(iqr_outliers(df[c].dropna()).sum()) for c in ["pm25", "no2"]},
         "skewness": {c: float(df[c].skew()) for c in ["pm25", "no2", "traffic_volume"]}}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    ax[0].hist(df.pm25.dropna().clip(upper=60), bins=60, color=C_PM)
    ax[0].set(title="Hourly PM2.5 (cut at 60)", xlabel="ug/m3", ylabel="Hours")
    ax[1].hist(df.no2.dropna(), bins=60, color=C_NO2); ax[1].set(title="Hourly NO2", xlabel="ppb")
    ax[2].hist(df.traffic_volume.dropna(), bins=60, color=C_TR); ax[2].set(title="Hourly traffic", xlabel="vehicles / h")
    save("fig_eda_distributions.png")

    mo = df.groupby(df.index.month)[["pm25", "no2"]].mean()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(mo.index, mo.pm25, "o-", color=C_PM, label="PM2.5 (ug/m3)")
    ax.plot(mo.index, mo.no2, "s-", color=C_NO2, label="NO2 (ppb)")
    ax.set(xticks=range(1, 13), xlabel="Month", title="Mean monthly seasonality"); ax.legend()
    save("fig_eda_monthly.png")
    S["monthly_means"] = mo.round(2).to_dict()

    if config.INDIA_FILE.exists():
        raw = load_india(config.INDIA_FILE)
        S["india"] = review_india(raw)
        d = build_delhi_dataset(raw)
        S["delhi"] = {"n_hours": len(d), "period": [str(d.index.min()), str(d.index.max())],
                      "missing_rate": d[["pm25", "no2"]].isna().mean().round(4).to_dict(),
                      "describe": d[["pm25", "no2"]].describe().round(2).to_dict(),
                      "share_hours_pm25_24h_over_who": float((d.pm25.rolling(24, min_periods=18).mean() > config.WHO_PM25_24H).mean()),
                      "share_hours_pm25_24h_over_cpcb_poor": float((d.pm25.rolling(24, min_periods=18).mean() > config.CPCB_PM25_POOR).mean())}
        m = d[["pm25", "no2"]].resample("ME").mean()
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(m.index, m.pm25, color=C_PM, label="PM2.5 (ug/m3)")
        ax.plot(m.index, m.no2, color=C_NO2, label="NO2 (ug/m3)")
        ax.axhline(config.CPCB_PM25_POOR, color="k", ls="--", lw=1, label="Indian AQI 'Poor' (90)")
        ax.axhline(config.WHO_PM25_24H, color="k", ls=":", lw=1, label="WHO 24 h PM2.5 (15)")
        ax.set(title="Delhi - monthly means (Air Quality Data in India)", ylabel="ug/m3"); ax.legend(fontsize=8)
        save("fig_eda_delhi.png")
    else:   # large Kaggle file not present: keep the results already computed
        print(f"{config.INDIA_FILE.name} missing: python main.py download (previous results kept)")
        old = read_json(config.EDA_FILE)
        S.update({k: old[k] for k in ("india", "delhi") if k in old})
    update_json(config.EDA_FILE, S)
