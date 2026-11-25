"""
linear_regression/analysis.py - Statistical analysis of traffic and pollution
=============================================================================
Part: data preparation and linear regression (BENZETTA Sami)

Hourly profiles of traffic and pollutants, Pearson and Spearman correlations,
gaps in the traffic data, review of Urban Traffic Density.
Called by: python main.py eda
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from common.eda import C_NO2, C_PM, C_TR, save
from common.loading import load_urban_traffic
from common.results import read_json, update_json
from linear_regression.traffic_data import review_urban_traffic


def analyse(df: pd.DataFrame) -> None:
    na = df["traffic_volume"].isna()
    g = (na != na.shift()).cumsum()
    S = {"traffic_long_gaps": [(str(df.index[g == k][0]), int(n)) for k, n in na.groupby(g).sum().items() if n > 168]}

    prof = df.assign(h=df.index.hour, we=np.where(df.index.dayofweek >= 5, "Weekend", "Weekday"))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for a, c, col, lab in [(ax[0], "traffic_volume", C_TR, "Traffic (veh./h)"),
                           (ax[1], "no2", C_NO2, "NO2 (ppb)"), (ax[2], "pm25", C_PM, "PM2.5 (ug/m3)")]:
        for we, ls in [("Weekday", "-"), ("Weekend", "--")]:
            m = prof[prof.we == we].groupby("h")[c].mean()
            a.plot(m.index, m.values, ls=ls, color=col, label=we)
        a.set(xlabel="Hour", ylabel=lab, xticks=range(0, 24, 3)); a.legend(fontsize=8)
    ax[1].set_title("Mean hourly profiles")
    save("fig_eda_hourly_profiles.png")
    hp = prof[prof.we == "Weekday"].groupby("h")[["traffic_volume", "no2", "pm25"]].mean()
    S["weekday_profile_peaks"] = {c: int(hp[c].idxmax()) for c in hp}

    c = df[["pm25", "no2", "traffic_volume", "temp_c", "rain_1h", "snow_1h", "clouds_all"]].dropna()
    corr = c.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.2, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .8})
    ax.set_title("Spearman correlations (hourly data)")
    save("fig_eda_correlations.png")
    S["spearman"] = corr.round(3).to_dict()
    S["pearson"] = c.corr().round(3).to_dict()

    if config.URBAN_TRAFFIC_FILE.exists():
        u = load_urban_traffic(config.URBAN_TRAFFIC_FILE)
        S["urban_traffic_density"] = review_urban_traffic(u)
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
        for a, col in zip(ax, ["City", "Weather", "Vehicle Type"]):
            vc = u[col].value_counts()
            a.barh(vc.index, vc.values / 1000, color="#7f8c8d")
            a.set(title=col, xlabel="thousands of rows")
        fig.suptitle("Urban Traffic Density (Kaggle): fictional cities and weather, almost uniform counts", fontsize=10)
        save("fig_eda_urban_traffic.png")
    else:
        print(f"{config.URBAN_TRAFFIC_FILE.name} missing: python main.py download (previous results kept)")
        old = read_json(config.EDA_FILE)
        if "urban_traffic_density" in old:
            S["urban_traffic_density"] = old["urban_traffic_density"]
    update_json(config.EDA_FILE, S)
