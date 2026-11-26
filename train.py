"""
Train and evaluate all agents of Project 12, save models, metrics and figures.

    python train.py            (takes a few minutes on a normal CPU)
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve)

from agents import AlertAgent, ForecastAgent, TrafficAgent
from agents.data_utils import (FIG_DIR, HORIZON, MODEL_DIR, POLLUTANTS, POOR_OR_WORSE,
                               TARGETS, TRAFFIC_CSV, add_calendar, load_air_daily, split_of)

warnings.filterwarnings("ignore")
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
metrics = {}

# ------------------------------------------------------------------ data
print("Loading air-quality data ...")
air = load_air_daily()
air["split"] = air["Date"].map(split_of)
metrics["data"] = {"rows_city_day": int(len(air)), "cities": int(air["City"].nunique()),
                   "date_min": str(air["Date"].min().date()), "date_max": str(air["Date"].max().date()),
                   "missing_share": air[POLLUTANTS + ["PM10", "AQI"]].isna().mean().round(3).to_dict()}

# ------------------------------------------------------------------ Agent 1: LSTM
print("Training the LSTM forecasting agent ...")
fa = ForecastAgent()
X, Y, meta, hist = fa.fit(air, epochs=25)
fa.save()
part = meta["Date"].map(split_of).to_numpy()
pred = fa.predict_windows(X)
true = fa._inverse(Y)

tid = [POLLUTANTS.index(t) for t in TARGETS]
last_obs = np.expm1(X[:, -1, tid] * fa.sd[tid] + fa.mu[tid])     # persistence baseline
fc_metrics = {}
te = part == "test"
for k in range(HORIZON):
    for j, tname in enumerate(TARGETS):
        c = 2 * k + j
        yt, yp, yb = true[te, c], pred[te, c], last_obs[te, j]
        fc_metrics[f"{tname}_day{k + 1}"] = {
            "MAE": float(mean_absolute_error(yt, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
            "R2": float(r2_score(yt, yp)),
            "baseline_MAE": float(mean_absolute_error(yt, yb)),
            "baseline_R2": float(r2_score(yt, yb))}
metrics["forecast"] = {"windows": {s: int((part == s).sum()) for s in ["train", "val", "test"]},
                       "test": fc_metrics, "loss_history": hist}
for k, v in fc_metrics.items():
    print(f"  {k:12s} MAE={v['MAE']:.1f}  R2={v['R2']:.3f}  | persistence MAE={v['baseline_MAE']:.1f}")

# ------------------------------------------------------------------ Agent 3: logistic
print("Training the logistic-regression alert agent ...")
fc_df = meta.copy()
fc_df["PM2.5_fc"], fc_df["NO2_fc"] = pred[:, 0], pred[:, 1]
ad = air.merge(fc_df, on=["City", "Date"], how="inner")
ad = add_calendar(ad).dropna(subset=["bucket_next", "SO2", "O3"])
ad["y"] = ad["bucket_next"].isin(POOR_OR_WORSE).astype(int)
aa = AlertAgent()
aa.fit(ad[ad.split == "train"], ad.loc[ad.split == "train", "y"].to_numpy())
aa.save()
t = ad[ad.split == "test"]
p = aa.predict_proba(t)
yhat = (p >= 0.5).astype(int)
base = t["AQI_Bucket"].isin(POOR_OR_WORSE).astype(int)       # "tomorrow = today" baseline
metrics["alert"] = {
    "rows": {s: int((ad.split == s).sum()) for s in ["train", "val", "test"]},
    "positive_rate_test": float(t["y"].mean()),
    "accuracy": float(accuracy_score(t.y, yhat)), "precision": float(precision_score(t.y, yhat)),
    "recall": float(recall_score(t.y, yhat)), "f1": float(f1_score(t.y, yhat)),
    "roc_auc": float(roc_auc_score(t.y, p)),
    "confusion": confusion_matrix(t.y, yhat).tolist(),
    "baseline_accuracy": float(accuracy_score(t.y, base)), "baseline_f1": float(f1_score(t.y, base)),
    "baseline_recall": float(recall_score(t.y, base)),
    "coefficients": aa.coefficients()}
print("  ", {k: round(v, 3) for k, v in metrics["alert"].items() if isinstance(v, float)})

# ------------------------------------------------------------------ Agent 2: linear regression
print("Training the linear-regression traffic agent ...")
traffic = pd.read_csv(TRAFFIC_CSV)
ta = TrafficAgent().fit(traffic, air, air["split"])
ta.save()
red = {m: ta.traffic_reduction(m) for m in ["peak_restriction", "odd_even", "private_ban"]}
ta.metrics["measure_reduction"] = red
metrics["traffic"] = ta.metrics
print("  ", {k: v for k, v in ta.metrics.items() if not isinstance(v, dict)}, red)

# Natural experiment: COVID-19 lockdown (25 Mar 2020) cut road traffic sharply.
cities6 = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Hyderabad", "Lucknow", "Ahmedabad", "Kolkata"]
def period(y):
    m = (air.Date >= f"{y}-04-01") & (air.Date <= f"{y}-05-15")
    return air[m & air.City.isin(cities6)].groupby("City")[["PM2.5", "NO2", "NOx", "CO"]].mean()
p19, p20 = period(2019), period(2020)
common = p19.dropna().index.intersection(p20.dropna().index)
change = ((p20.loc[common] - p19.loc[common]) / p19.loc[common] * 100).round(1)
pred_drop = [ta.nox_coef * (p20.loc[c, "NOx"] - p19.loc[c, "NOx"]) / p19.loc[c, "PM2.5"] * 100
             for c in common]
change["PM2.5_predicted_by_model_%"] = np.round(pred_drop, 1)
metrics["lockdown"] = change.to_dict(orient="index")
print(change)

json.dump(metrics, open(MODEL_DIR / "metrics.json", "w"), indent=2)

# history file used by the interface (so the app does not need the raw CSVs)
air[["City", "Date"] + POLLUTANTS + ["PM10", "AQI", "AQI_Bucket"]].to_csv(
    MODEL_DIR / "history_city_day.csv.gz", index=False, compression="gzip")

# ------------------------------------------------------------------ figures
print("Saving figures ...")
h = np.array(hist)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(range(1, len(h) + 1), h[:, 0], color=BLUE, lw=2, label="Train")
ax.plot(range(1, len(h) + 1), h[:, 1], color=ORANGE, lw=2, label="Validation")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (scaled log values)")
ax.set_title("LSTM training curve", loc="left", color=INK); ax.legend(frameon=False)
fig.savefig(FIG_DIR / "lstm_loss.png"); plt.close(fig)

m = (meta.City == "Delhi").to_numpy() & te
d = meta.loc[m, "Date"] + pd.Timedelta(days=1)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(d, true[m, 0], color=INK2, lw=1.5, label="Measured")
ax.plot(d, pred[m, 0], color=BLUE, lw=2, label="LSTM forecast (day +1)")
ax.axhline(90, color=ORANGE, lw=1, ls="--"); ax.text(d.iloc[0], 95, "Poor threshold (90)", color=INK2, fontsize=8)
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Delhi - next-day PM2.5, test period", loc="left", color=INK)
ax.legend(frameon=False); fig.savefig(FIG_DIR / "lstm_delhi_test.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.2, 4))
idx = np.random.RandomState(0).choice(np.where(te)[0], 3000, replace=False)
ax.scatter(true[idx, 0], pred[idx, 0], s=8, color=BLUE, alpha=0.35, edgecolors="none")
lim = np.percentile(true[te, 0], 99.5); ax.plot([0, lim], [0, lim], color=INK2, lw=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("Measured PM2.5"); ax.set_ylabel("Forecast PM2.5")
ax.set_title("Forecast vs measured (test)", loc="left", color=INK)
fig.savefig(FIG_DIR / "lstm_scatter.png"); plt.close(fig)

fpr, tpr, _ = roc_curve(t.y, p)
fig, ax = plt.subplots(figsize=(4.2, 4))
ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"Logistic regression (AUC={metrics['alert']['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("Alert agent - ROC curve (test)", loc="left", color=INK); ax.legend(frameon=False, loc="lower right")
fig.savefig(FIG_DIR / "alert_roc.png"); plt.close(fig)

cm = np.array(metrics["alert"]["confusion"])
fig, ax = plt.subplots(figsize=(3.8, 3.4)); ax.grid(False)
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else INK)
ax.set_xticks([0, 1], ["No alert", "Alert"]); ax.set_yticks([0, 1], ["Not poor", "Poor or worse"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual (tomorrow)")
ax.set_title("Confusion matrix (test)", loc="left", color=INK)
fig.savefig(FIG_DIR / "alert_confusion.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
g = traffic.groupby("Vehicle Type")["Traffic Density"].mean().sort_values()
axs[0].barh(g.index, g.values, color=BLUE, height=0.6)
axs[0].set_xlabel("Mean traffic density"); axs[0].set_title("By vehicle type", loc="left", color=INK)
g2 = traffic.groupby("Hour Of Day")["Traffic Density"].mean()
axs[1].plot(g2.index, g2.values, color=BLUE, lw=2)
axs[1].set_xlabel("Hour of day"); axs[1].set_title("By hour of day", loc="left", color=INK)
fig.savefig(FIG_DIR / "traffic_profile.png"); plt.close(fig)

a = air.dropna(subset=["PM2.5", "NOx"]).sample(4000, random_state=0)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.scatter(a["NOx"], a["PM2.5"], s=6, color=BLUE, alpha=0.3, edgecolors="none")
ax.set_xlim(0, a["NOx"].quantile(0.99)); ax.set_ylim(0, a["PM2.5"].quantile(0.99))
ax.set_xlabel("NOx (ppb)"); ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title(f"PM2.5 vs NOx (r = {ta.metrics['corr_with_pm25']['NOx']:.2f})", loc="left", color=INK)
fig.savefig(FIG_DIR / "pm25_vs_nox.png"); plt.close(fig)

ch = change[["PM2.5", "NO2", "CO"]]
fig, ax = plt.subplots(figsize=(8, 3.4))
xs = np.arange(len(ch)); w = 0.26
for i, (col, colr) in enumerate(zip(ch.columns, [BLUE, ORANGE, AQUA])):
    ax.bar(xs + (i - 1) * w, ch[col], w - 0.03, color=colr, label=col)
ax.axhline(0, color=INK2, lw=1); ax.set_xticks(xs, ch.index)
ax.set_ylabel("% change"); ax.legend(frameon=False, ncol=3)
ax.set_title("Lockdown 2020 vs 2019 (1 Apr - 15 May)", loc="left", color=INK)
fig.savefig(FIG_DIR / "lockdown_change.png"); plt.close(fig)
print("Done. Models in models/, figures in figures/.")
