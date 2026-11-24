"""viz.py - figures shared by the notebook and the report."""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from .data import ALERT_THRESHOLD, ROOT
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
C = {"blue": "#1f6feb", "orange": "#e07b00", "green": "#2e9e5b", "red": "#c62828", "grey": "#667385"}

def _save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=150); return fig

def fig_overview(df):
    """Mean PM2.5 and traffic of all cities + the 5 cities with the highest PM2.5."""
    top = df.groupby("City")["PM2.5"].mean().sort_values(ascending=False).index[:5]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    for c in top:
        g = df[df["City"] == c].set_index("Date")
        ax[0].plot(g.index, g["PM2.5"].rolling(7, min_periods=4).mean(), lw=1.1, label=c)
    m = df.groupby("Date")["PM2.5"].mean(); ax[0].plot(m.index, m.rolling(7, min_periods=4).mean(), "k", lw=2, label="mean of all cities")
    ax[0].axhline(ALERT_THRESHOLD, color=C["red"], ls="--", lw=1); ax[0].set_ylabel("PM2.5 (AQI points), 7-day mean"); ax[0].legend(ncol=3, fontsize=7)
    t = df.groupby("Date")["Traffic_Index"].mean(); ax[1].plot(t.index, t.rolling(7, min_periods=4).mean(), color=C["blue"])
    ax[1].axvline(np.datetime64("2020-03-15"), color=C["grey"], ls=":"); ax[1].text(np.datetime64("2020-03-20"), t.max() * 0.98, "Covid-19 lockdowns", fontsize=8, color=C["grey"], va="top")
    ax[1].set_ylabel("Traffic index (1 = typical day)"); ax[0].set_title("Air quality and traffic (31 US cities)")
    return _save(fig, "01_overview.png")

def fig_traffic(df, traffic_agent):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    x = df["Traffic_Index"] - df.groupby("City")["Traffic_Index"].transform("mean"); y = df["PM2.5"] - df.groupby("City")["PM2.5"].transform("mean")
    ax[0].scatter(x, y, s=2, alpha=.25, color=C["blue"]); ax[0].set_xlim(-0.7, 1.0); ax[0].set_ylim(-60, 100)
    ax[0].set_xlabel("traffic index (minus city mean)"); ax[0].set_ylabel("PM2.5 (minus city mean)"); ax[0].set_title("PM2.5 vs traffic, within cities")
    v = list(traffic_agent.corr_city.values()); ax[1].hist(v, bins=12, color=C["blue"]); ax[1].axvline(0, color="k", lw=1)
    ax[1].set_xlabel("Pearson r between traffic and PM2.5"); ax[1].set_ylabel("number of cities"); ax[1].set_title("Correlation city by city")
    return _save(fig, "02_traffic.png")

def fig_loss(history):
    fig, ax = plt.subplots(figsize=(5.5, 3.4)); ax.plot(history["train"], label="train", color=C["blue"]); ax.plot(history["val"], label="validation", color=C["orange"])
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (standardised)"); ax.legend(); ax.set_title("LSTM training curve")
    return _save(fig, "03_lstm_loss.png")

def pick_city(system):
    """City with the most variable PM2.5 during the test period (more interesting to look at)."""
    te = system.masks[2]; s = {c: system.Y[te & (system.meta["City"] == c).values, 0].std() for c in system.data.cities}
    return max(s, key=s.get)

def fig_forecast(system, city=None, n=120):
    city = city or pick_city(system); te = system.masks[2]; idx = np.where(te & (system.meta["City"] == city).values)[0][:n]
    dates = system.meta["Date"].values[idx] + np.timedelta64(1, "D")
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for a, j, name in ((ax[0], 0, "PM2.5 (AQI points)"), (ax[1], 1, "NO2")):
        a.plot(dates, system.Y[idx, j], color="k", lw=1.3, label="actual"); a.plot(dates, system.P[idx, j], color=C["orange"], lw=1.3, label="LSTM forecast"); a.set_ylabel(name)
    ax[0].axhline(ALERT_THRESHOLD, color=C["red"], ls="--", lw=1); ax[0].legend(); ax[0].set_title(f"{city.title()}: next-day forecast on test days")
    fig.autofmt_xdate()
    return _save(fig, "04_forecast.png")

def fig_scatter(system):
    te = system.masks[2]; fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, j, name in ((ax[0], 0, "PM2.5"), (ax[1], 1, "NO2")):
        a.scatter(system.Y[te, j], system.P[te, j], s=3, alpha=.3, color=C["blue"]); lim = [0, max(system.Y[te, j].max(), system.P[te, j].max())]
        a.plot(lim, lim, "k--", lw=1); a.set_xlabel(f"actual {name}"); a.set_ylabel(f"forecast {name}"); a.set_title(name)
    return _save(fig, "05_scatter.png")

def fig_alert(system):
    from .models import classification_report
    te = system.masks[2]; y = system.y[te]; p = system.alert.proba(system.F[te])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6)); ts = np.linspace(0, 1, 101); tpr, fpr = [], []
    for t in ts:
        r = classification_report(y, p, t); tpr.append(r["recall"]); fpr.append(r["fp"] / max(r["fp"] + r["tn"], 1))
    ax[0].plot(fpr, tpr, color=C["blue"], label=f"AUC = {system.metrics['alert_test']['auc']:.3f}"); ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("recall"); ax[0].legend(); ax[0].set_title("ROC curve (test)")
    r = system.metrics["alert_test"]; cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]]); ax[1].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax[1].text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[1].set_xticks([0, 1], ["no alert", "alert"]); ax[1].set_yticks([0, 1], ["no peak", "peak"]); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("actual")
    ax[1].set_title(f"Confusion matrix (threshold {r['threshold']:.2f})")
    return _save(fig, "06_alert.png")

def fig_architecture():
    fig, ax = plt.subplots(figsize=(9, 3.8)); ax.axis("off")
    ctr = {"DataAgent\n(clean, windows)": (0.11, 0.5), "TrafficAgent\n(linear regression)": (0.40, 0.8), "ForecastAgent\n(LSTM)": (0.40, 0.2),
           "AlertAgent\n(logistic regression)": (0.66, 0.2), "CoordinatorAgent\n(restriction level)": (0.89, 0.5)}
    for t, (x, y) in ctr.items():
        ax.text(x, y, t, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.5", fc="#e8f0fe", ec=C["blue"]))
    k = list(ctr.values())
    def A(i, j, sa=48, sb=48):
        ax.annotate("", xy=k[j], xytext=k[i], arrowprops=dict(arrowstyle="->", color=C["grey"], lw=1.5, shrinkA=sa, shrinkB=sb))
    A(0, 1, 50, 50); A(0, 2, 50, 50); A(2, 3, 42, 55); A(3, 4, 55, 52); A(1, 4, 55, 52)
    ax.text(0.5, 0.97, "Multi-agent architecture of Project 12", ha="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1)
    return _save(fig, "00_architecture.png")

def make_all(system):
    df = system.data.df
    fig_architecture(); fig_overview(df); fig_traffic(df[df["Date"] < system.val_start], system.traffic)
    if system.metrics.get("lstm_history"): fig_loss(system.metrics["lstm_history"])
    fig_forecast(system); fig_scatter(system); fig_alert(system); plt.close("all")
