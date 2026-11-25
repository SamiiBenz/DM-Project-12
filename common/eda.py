"""
common/eda.py - Exploratory data analysis
=========================================
Part: data collection and preparation (BENZETTA Sami)

    python main.py eda

Runs the general exploration (coverage, missing values, descriptive
statistics), then the analysis specific to each model part:
  lstm/analysis.py                 PM2.5 / NO2 concentrations, Delhi
  linear_regression/analysis.py    traffic, correlations, Urban Traffic Density
  logistic_regression/analysis.py  pollution categories
Results: reports/eda_summary.json and reports/figures/fig_eda_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from common.dataset import build_dataset  # noqa: E402
from common.loading import epa_site_summary, load_epa, load_traffic  # noqa: E402
from common.results import update_json  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
C_PM, C_NO2, C_TR = "#1f5f8b", "#c0392b", "#27ae60"


def save(name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / name, bbox_inches="tight")
    plt.close()


def common_eda():
    pm_raw, no2_raw = load_epa(config.EPA_PM25_FILE), load_epa(config.EPA_NO2_FILE)
    tr_raw = load_traffic(config.TRAFFIC_FILE)
    df = build_dataset(pm_raw, no2_raw, tr_raw)
    cols = ["pm25", "no2", "traffic_volume", "temp_c", "rain_1h", "snow_1h", "clouds_all"]
    S = {"raw": {"pm25_rows": len(pm_raw), "no2_rows": len(no2_raw), "traffic_rows": len(tr_raw),
                 "traffic_duplicate_rows": int(tr_raw["datetime"].duplicated().sum()),
                 "traffic_period": [str(tr_raw.datetime.min()), str(tr_raw.datetime.max())],
                 "pm25_sites": epa_site_summary(pm_raw).astype(str).to_dict("records"),
                 "no2_sites": epa_site_summary(no2_raw).astype(str).to_dict("records")},
         "study_site": config.STUDY_SITE, "merged_hours": len(df),
         "merged_period": [str(df.index.min()), str(df.index.max())],
         "missing_rate": df[cols].isna().mean().round(4).to_dict(),
         "describe": df[cols].describe().round(2).to_dict()}

    d = df[["pm25", "no2", "traffic_volume"]].resample("D").mean()
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    ax[0].plot(d.index, d.pm25, color=C_PM, lw=0.7)
    ax[0].axhline(config.WHO_PM25_24H, color="k", ls=":", lw=1, label="WHO 24 h guideline (15)")
    ax[0].set_ylabel("PM2.5 (ug/m3)"); ax[0].legend(fontsize=8)
    ax[1].plot(d.index, d.no2, color=C_NO2, lw=0.7); ax[1].set_ylabel("NO2 (ppb)")
    ax[2].plot(d.index, d.traffic_volume, color=C_TR, lw=0.7); ax[2].set_ylabel("Traffic (veh./h)")
    ax[0].set_title("Daily means - near-road station 27-053-0962 and I-94 traffic")
    save("fig_eda_timeseries.png")

    miss = df[["pm25", "no2", "traffic_volume"]].isna().resample("ME").mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3))
    for col, cl in [("pm25", C_PM), ("no2", C_NO2), ("traffic_volume", C_TR)]:
        ax.plot(miss.index, miss[col], color=cl, label=col)
    ax.set(ylabel="% of hours missing", title="Share of missing values per month"); ax.legend(fontsize=8)
    save("fig_eda_missing.png")
    update_json(config.EDA_FILE, S)
    return df


def main() -> None:
    from linear_regression.analysis import analyse as analyse_traffic
    from logistic_regression.analysis import analyse as analyse_risk
    from lstm.analysis import analyse as analyse_concentrations
    df = common_eda()
    analyse_concentrations(df)
    analyse_traffic(df)
    analyse_risk(df)
    print("EDA finished:", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
