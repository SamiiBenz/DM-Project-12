"""
logistic_regression/train_logistic.py - Logistic regression: risk classes and alerts
====================================================================================
Part: logistic regression and health alerts (HASSINE Imane)    python main.py train-logistic

Target: category of the NEXT 24 HOURS (Low / Moderate / High), predicted at hour t.
  A  (system)  : observations + LSTM forecasts of the next 24 h. On the training period
                 the forecasts are out-of-fold (see lstm/train_lstm.py), so they are never
                 in-sample. Trained on the training period.
  B  (ablation): observations only, trained on the training period, to measure what the
                 LSTM forecast adds.
  For A and B the alert threshold on P(High) is chosen on the validation period
  (largest threshold keeping a recall >= 80 %).
  Reference    : persistence ("the next 24 hours will be like the last 24 hours").
  D  (Delhi)   : binary alert "mean PM2.5 of the next 24 h above 90 ug/m3" (Indian AQI
                 'Poor'), on Air Quality Data in India; threshold chosen on validation (F1).
-> saved_models/logistic_regression.joblib (used by the risk agent)
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from common.dataset import load_full_dataset  # noqa: E402
from common.eda import save as savefig  # noqa: E402
from common.metrics import binary_metrics, classification_metrics  # noqa: E402
from common.results import update_json  # noqa: E402
from common.split import chronological_split  # noqa: E402
from logistic_regression import logistic_model as lm  # noqa: E402
from logistic_regression.risk_classes import add_forward_targets, add_rolling_features  # noqa: E402
from lstm.time_series import load_delhi_dataset  # noqa: E402

C_PM, C_NO2, C_PRED, C_GREY = "#1f5f8b", "#c0392b", "#e67e22", "#7f8c8d"


def forecasts(preds: pd.DataFrame, split: str) -> pd.DataFrame:
    """LSTM forecasts indexed by the hour t at which they were made."""
    p = preds[preds.split == split].set_index("origin_time")
    return p[["pm25_fwd24_pred", "no2_fwd24max_pred"]].rename(
        columns={"pm25_fwd24_pred": "pm25_next24_pred", "no2_fwd24max_pred": "no2_next24max_pred"})


def run_minneapolis(train, val, test, preds, results):
    train_f, val_f, test_f = (p.join(forecasts(preds, k)) for p, k in ((train, "train"), (val, "val"), (test, "test")))
    base, fc = lm.BASE_FEATURES, lm.BASE_FEATURES + lm.FORECAST_FEATURES
    mA = lm.fit(train_f, fc)                                 # A: + out-of-sample LSTM forecasts
    thrA = lm.choose_alert_threshold(mA, val_f, fc)
    mB = lm.fit(train, base)                                 # B: observations only
    thrB = lm.choose_alert_threshold(mB, val, base)
    d = test_f[fc + ["risk_next24", "risk"]].dropna()
    d = d[(d["risk_next24"] >= 0) & (d["risk"] >= 0)]
    y = d["risk_next24"].astype(int).to_numpy()
    dist = {k: {str(int(a)): int(b) for a, b in p["risk_next24"].value_counts().sort_index().items()}
            for k, p in (("train", train), ("val", val), ("test", test))}
    out = {"classes": config.RISK_LABELS, "horizon_hours": config.FORECAST_HOURS, "n_test": int(len(d)),
           "class_distribution": dist}
    probs = {}
    for name, m, feats, thr in [("A_with_lstm_forecast", mA, fc, thrA),
                                ("B_observations_only", mB, base, thrB)]:
        out[name] = res = classification_metrics(y, m.predict(d[feats]))
        p = lm.p_high(m, d[feats])
        probs[name] = p
        res.update(features=feats, alert_threshold=thr, auc_high=float(roc_auc_score(y == 2, p)),
                          alert=binary_metrics(y == 2, p >= thr))
    persist = d["risk"].astype(int).to_numpy()
    out["persistence"] = classification_metrics(y, persist)
    out["persistence"]["alert"] = binary_metrics(y == 2, persist == 2)
    results["logistic"] = out

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (name, title) in zip(ax, [("A_with_lstm_forecast", "Logistic + LSTM forecast"),
                                      ("B_observations_only", "Logistic, observations only"),
                                      ("persistence", "Persistence (last 24 h)")]):
        cm = np.array(out[name]["confusion_matrix"])
        cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                       color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
        a.set_xticks(range(3), config.RISK_LABELS); a.set_yticks(range(3), config.RISK_LABELS)
        a.set(title=f"{title}\nmacro F1 = {out[name]['f1_macro']:.3f}", xlabel="Predicted", ylabel="Actual"); a.grid(False)
    savefig("fig_logistic_confusion.png")
    pA = pd.Series(probs["A_with_lstm_forecast"], index=d.index)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(pA.index, pA.values, lw=0.6, color=C_PRED, label="P(High) - model A")
    hi = d.index[d["risk_next24"] == 2]
    ax.scatter(hi, np.full(len(hi), 1.02), s=4, color=C_NO2, label="Hours followed by a real 'High' day")
    ax.axhline(0.5, color=C_GREY, ls=":", lw=1)
    ax.set(ylim=(0, 1.06), ylabel="Probability", title="Probability of a high-risk next 24 hours (test period, 2018)")
    ax.legend(loc="upper right", fontsize=8)
    savefig("fig_logistic_proba.png")
    return {"system": mA, "system_features": fc, "alert_threshold_system": thrA,
            "ablation": mB, "ablation_features": base, "alert_threshold_ablation": thrB}


def delhi_table() -> pd.DataFrame:
    d = add_forward_targets(add_rolling_features(load_delhi_dataset()))
    m = d.index.month
    d["month_sin"], d["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    nxt = d["pm25_fwd24"].shift(-1)                          # mean PM2.5 of t+1 .. t+24
    d["poor_next24"] = np.where(nxt.isna(), np.nan, (nxt > config.CPCB_PM25_POOR).astype(float))
    return d


def run_delhi(results):
    tr, va, te, cuts = chronological_split(delhi_table())
    feats, tgt = lm.DELHI_FEATURES, "poor_next24"
    m = lm.fit(tr, feats, target=tgt)
    v = va[feats + [tgt]].dropna()
    thr = lm.best_f1_threshold(v[tgt].to_numpy() == 1, lm.p_high(m, v[feats]))
    t = te[feats + [tgt]].dropna()
    y, p = t[tgt].to_numpy() == 1, lm.p_high(m, t[feats])
    out = {"target": "mean PM2.5 of the next 24 h > 90 ug/m3 (Indian AQI 'Poor')", "splits": cuts,
           "share_poor": {k: float(x[tgt].mean()) for k, x in (("train", tr), ("val", va), ("test", te))},
           "threshold": thr, "n_test": int(len(t)), "auc": float(roc_auc_score(y, p)),
           "logistic": binary_metrics(y, p >= thr),
           "persistence": binary_metrics(y, t["pm25_24h"].to_numpy() > config.CPCB_PM25_POOR)}
    results["logistic_delhi"] = out
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t.index, p, lw=0.6, color=C_PRED, label="P(Poor next 24 h)")
    ax.scatter(t.index[y], np.full(y.sum(), 1.02), s=3, color=C_NO2, label="Hours followed by a real 'Poor' day")
    ax.axhline(thr, color=C_GREY, ls=":", lw=1, label=f"Alert threshold {thr:.2f}")
    ax.set(ylim=(0, 1.06), ylabel="Probability", title="Delhi - probability of a 'Poor' next 24 hours (test period)")
    ax.legend(loc="lower left", fontsize=8)
    savefig("fig_logistic_delhi.png")
    return {"delhi": m, "delhi_features": feats, "delhi_threshold": thr}


def main() -> None:
    if not config.PREDICTIONS_FILE.exists():
        raise FileNotFoundError("LSTM forecasts missing: run python main.py train-lstm first")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test, _ = chronological_split(load_full_dataset())
    preds = pd.read_csv(config.PREDICTIONS_FILE, parse_dates=["datetime", "origin_time"])
    results = {}
    bundle = run_minneapolis(train, val, test, preds, results)
    bundle.update(run_delhi(results))
    joblib.dump(bundle, config.LOGISTIC_MODELS_FILE)
    update_json(config.METRICS_FILE, results)
    print("Logistic regression: results saved in", config.METRICS_FILE)


if __name__ == "__main__":
    main()
