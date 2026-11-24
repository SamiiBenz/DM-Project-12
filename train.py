"""Train everything, print the metrics, save models/metrics.json + models/dataset.json + figures.  Usage: python train.py"""
import json
import matplotlib; matplotlib.use("Agg")
import pandas as pd
from src import data, viz
from src.agents import AirQualitySystem
s = AirQualitySystem(retrain=True, verbose=True)
m = {k: v for k, v in s.metrics.items() if k != "lstm_history"}
json.dump(m, open("models/metrics.json", "w"), indent=2, default=float)
json.dump(s.metrics["lstm_history"], open("models/lstm_history.json", "w"))

# facts about the dataset (used by the report and the slides)
raw = data.load_raw(); df = s.data.df; sel = s.data.cities
info = dict(cities=sel, n_cities_total=int(raw["City"].nunique()), rows_raw=int(len(raw)), rows_clean=int(len(df)), date_min=str(df["Date"].min().date()), date_max=str(df["Date"].max().date()),
            windows=int(len(s.X)), val_start=str(pd.Timestamp(s.val_start).date()), test_start=str(pd.Timestamp(s.cutoff).date()),
            missing_pct_raw={c: round(100 * float(raw[k].isna().mean()), 1) for c, k in (("PM2.5", "pm25_median"), ("NO2", "no2_median"), ("Temperature", "temperature_median"), ("Traffic", "mil_miles"))},
            alert_share_overall=float((df["PM2.5"] >= data.ALERT_THRESHOLD).mean()),
            per_city={c: dict(rows=int(len(g)), pm25_mean=float(g["PM2.5"].mean()), alert_share=float((g["PM2.5"] >= data.ALERT_THRESHOLD).mean())) for c, g in df.groupby("City")})
json.dump(info, open("models/dataset.json", "w"), indent=2)
viz.make_all(s)
print(json.dumps(m, indent=2, default=float))
