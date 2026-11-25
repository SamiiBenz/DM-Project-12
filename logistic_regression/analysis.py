"""
logistic_regression/analysis.py - Analysis of the pollution categories
======================================================================
Part: logistic regression and health alerts (HASSINE Imane)

Justifies the categories: how often the EPA and WHO thresholds are exceeded,
class distribution per year. Called by: python main.py eda
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

import config
from common.eda import save
from common.results import update_json


def analyse(df: pd.DataFrame) -> None:
    S = {"risk_distribution": {str(k): int(v) for k, v in df["risk"].value_counts().sort_index().items()},
         "threshold_counts": {
             "pm25_24h_over_aqi_usg_35_4": int((df["pm25_24h"] > config.AQI_PM25_BREAKPOINTS[2]).sum()),
             "pm25_24h_over_who_15": int((df["pm25_24h"] > config.WHO_PM25_24H).sum()),
             "pm25_24h_over_aqi_good_9": int((df["pm25_24h"] > config.AQI_PM25_BREAKPOINTS[1]).sum()),
             "no2_over_aqi_good_53": int((df["no2"] > config.AQI_NO2_BREAKPOINTS[1]).sum()),
             "no2_over_aqi_usg_100": int((df["no2"] > config.AQI_NO2_BREAKPOINTS[2]).sum())}}
    valid = df[df["risk"] >= 0]
    by_year = valid.groupby([valid.index.year, "risk"]).size().unstack(fill_value=0)
    by_year.columns = [config.RISK_LABELS[int(c)] for c in by_year.columns]
    S["risk_by_year"] = by_year.to_dict(orient="index")
    share = by_year.div(by_year.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bottom = None
    for lab, col in zip(config.RISK_LABELS, ["#27ae60", "#f39c12", "#c0392b"]):
        ax.bar(share.index.astype(str), share[lab], bottom=bottom, color=col, label=lab)
        bottom = share[lab] if bottom is None else bottom + share[lab]
    ax.set(ylabel="% of hours", title="Risk category of the last 24 hours, per year (Minneapolis)")
    ax.legend(fontsize=8, loc="lower right")
    save("fig_eda_risk_classes.png")
    update_json(config.EDA_FILE, S)
