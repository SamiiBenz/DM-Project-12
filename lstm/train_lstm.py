"""
lstm/train_lstm.py - Training, validation and evaluation of the LSTM
====================================================================
Part: LSTM forecasting (BOUCHATAL Zakaria)              python main.py train-lstm

1. Minneapolis (EPA + UCI traffic), two models with the same inputs:
   - next-hour model: PM2.5 and NO2 at t+1 h, compared with a SimpleRNN,
     persistence and a seasonal naive forecast;
   - next-day model: mean PM2.5 and maximum NO2 over the next 24 hours (used
     by the alert), compared with persistence (last 24 hours).
   -> saved_models/lstm_minneapolis_1h.keras and lstm_minneapolis_24h.keras
2. Delhi (Air Quality Data in India): next-hour model, without traffic.
The test set is only used for the final evaluation.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from common.dataset import load_full_dataset  # noqa: E402
from common.eda import save as savefig  # noqa: E402
from common.metrics import regression_metrics  # noqa: E402
from common.results import update_json  # noqa: E402
from common.split import chronological_split, fit_scaler  # noqa: E402
from lstm.lstm_model import build_lstm, build_simple_rnn, predict_original_scale, train_model  # noqa: E402
from lstm.time_series import load_delhi_dataset, make_sequences  # noqa: E402

C_PM, C_NO2, C_PRED, C_GREY = "#1f5f8b", "#c0392b", "#e67e22", "#7f8c8d"
NAMES = {"pm25": "PM2.5 (t+1 h)", "no2": "NO2 (t+1 h)", "pm25_fwd24": "PM2.5 mean, next 24 h",
         "no2_fwd24max": "NO2 max, next 24 h"}


def baselines(part: pd.DataFrame, target: str, idx: pd.DatetimeIndex) -> dict:
    """Naive forecasts for the target rows idx (= t+1), using only data up to t."""
    if target in ("pm25", "no2"):
        return {"Persistence": part[target].shift(1).reindex(idx).to_numpy(),            # y(t+1) = y(t)
                "Seasonal naive (D-1)": part[target].shift(24).reindex(idx).to_numpy()}   # same hour yesterday
    if target == "pm25_fwd24":   # next 24 h mean = mean of the last 24 h
        return {"Persistence": part["pm25"].rolling(24, min_periods=18).mean().shift(1).reindex(idx).to_numpy()}
    return {"Persistence": part["no2"].rolling(24, min_periods=18).max().shift(1).reindex(idx).to_numpy()}


def comparison_figure(comp, targs, name, tag):
    fig, ax = plt.subplots(1, len(targs), figsize=(5 * len(targs), 3.6), squeeze=False)
    for a, c in zip(ax[0], targs):
        labels = [k for k in comp[c] if k != "n_test"]
        vals = [comp[c][k]["RMSE"] for k in labels]
        bars = a.bar(range(len(labels)), vals, color=[C_PRED, "#f5b041", C_GREY, "#bdc3c7"][:len(labels)])
        a.set_xticks(range(len(labels)), [k.split(" ")[0].replace("Persistence", "Persist.") for k in labels], fontsize=8)
        a.set(title=f"{name} - test RMSE\n{NAMES[c]}", ylabel="RMSE")
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    savefig(f"fig_lstm_vs_baselines_{name.lower()}_{tag}.png")


def next_day_figure(pr_t: pd.DataFrame, test: pd.DataFrame, name: str) -> None:
    """Next-24-hour forecasts made every day at 08:00 over the test period."""
    w = pr_t[pr_t["origin_time"].dt.hour == 8]
    pm_p = test["pm25"].rolling(24, min_periods=18).mean().shift(1).reindex(w.index)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax[0].plot(w.index, w["pm25_fwd24_true"], color=C_PM, lw=1.2, label="Measured")
    ax[0].plot(w.index, w["pm25_fwd24_pred"], color=C_PRED, lw=1.0, ls="--", label="LSTM forecast")
    ax[0].plot(w.index, pm_p, color=C_GREY, lw=0.8, ls=":", label="Persistence (last 24 h)")
    ax[0].axhline(config.WHO_PM25_24H, color="k", ls=":", lw=1, label="WHO 24 h guideline (15)")
    ax[0].set_ylabel("PM2.5, mean of next 24 h (ug/m3)"); ax[0].legend(fontsize=8, loc="upper right")
    ax[1].plot(w.index, w["no2_fwd24max_true"], color=C_NO2, lw=1.2, label="Measured")
    ax[1].plot(w.index, w["no2_fwd24max_pred"], color=C_PRED, lw=1.0, ls="--", label="LSTM forecast")
    ax[1].axhline(config.AQI_NO2_BREAKPOINTS[1], color="k", ls=":", lw=1, label="EPA AQI 'Good' limit (53)")
    ax[1].set_ylabel("NO2, max of next 24 h (ppb)"); ax[1].legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"{name} - next-24-hour forecasts made each day at 08:00 (test period)")
    savefig(f"fig_lstm_next24_{name.lower()}.png")


def lstm_experiment(train, val, test, feats, targs, name, unit_no2, with_rnn):
    scaler = fit_scaler(train, feats)                    # fitted on TRAIN only
    t_mean, t_std = train[targs].mean().to_numpy(), train[targs].std().to_numpy()

    def scaled(part):
        s = part.copy()
        s[feats] = scaler.transform(part[feats])
        for i, c in enumerate(targs):
            s["y_" + c] = (part[c] - t_mean[i]) / t_std[i]
        return s

    yc, W = ["y_" + c for c in targs], config.LSTM_WINDOW
    Xtr, ytr, _ = make_sequences(scaled(train), feats, yc, W)
    Xva, yva, iva = make_sequences(scaled(val), feats, yc, W)
    Xte, _, ite = make_sequences(scaled(test), feats, yc, W)
    res = {"n_sequences": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
           "window_hours": W, "horizon_hours": config.LSTM_HORIZON, "features": feats, "targets": targs}
    print(f"[LSTM {name}] sequences: train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

    t0 = time.time()
    lstm = build_lstm(W, len(feats), len(targs))
    hist = train_model(lstm, Xtr, ytr, Xva, yva)
    res.update(train_seconds=round(time.time() - t0, 1), epochs_run=len(hist["loss"]),
               n_params=int(lstm.count_params()))
    models, hist_rnn = [("LSTM", lstm)], None
    if with_rnn:
        rnn = build_simple_rnn(W, len(feats), len(targs))
        hist_rnn = train_model(rnn, Xtr, ytr, Xva, yva)
        res["rnn_epochs_run"] = len(hist_rnn["loss"])
        models.append(("SimpleRNN", rnn))

    y_true = test.loc[ite, targs].to_numpy()
    preds = {k: predict_original_scale(m, Xte, t_mean, t_std) for k, m in models}
    comp = {}
    for i, c in enumerate(targs):
        base = baselines(test, c, ite)
        ok = np.all([~np.isnan(v) for v in base.values()], axis=0)
        comp[c] = {k: regression_metrics(y_true[ok, i], p[ok, i]) for k, p in preds.items()}
        comp[c].update({k: regression_metrics(y_true[ok, i], v[ok]) for k, v in base.items()})
        comp[c]["n_test"] = int(ok.sum())
    res["test_metrics"] = comp

    peaks = {}                                       # peak = value above the 90th percentile of TRAIN
    for i, c in enumerate(t for t in targs if t in ("pm25", "no2")):
        thr = float(train[c].quantile(0.90))
        yt, yp = y_true[:, i] > thr, preds["LSTM"][:, i] > thr
        tp = int((yt & yp).sum())
        pr, rc = tp / max(int(yp.sum()), 1), tp / max(int(yt.sum()), 1)
        peaks[c] = {"threshold_p90_train": thr, "n_true_peaks": int(yt.sum()), "precision": pr,
                    "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-9)}
    if peaks:
        res["peak_detection"] = peaks

    pval = predict_original_scale(lstm, Xva, t_mean, t_std)
    frames = []
    for split, idx, part, p in (("val", iva, val, pval), ("test", ite, test, preds["LSTM"])):
        f = pd.DataFrame({"datetime": idx, "origin_time": idx - pd.Timedelta(hours=config.LSTM_HORIZON), "split": split})
        for i, c in enumerate(targs):
            f[c + "_true"], f[c + "_pred"] = part.loc[idx, c].values, p[:, i]
        frames.append(f)
    pred_df = pd.concat(frames, ignore_index=True)
    meta = {"scaler": scaler, "target_mean": t_mean, "target_std": t_std, "features": feats,
            "targets": targs, "window": W, "peak_thresholds": {c: v["threshold_p90_train"] for c, v in peaks.items()}}

    # ---- figures
    fig, ax = plt.subplots(1, 2 if with_rnn else 1, figsize=(10 if with_rnn else 5.5, 3.4), squeeze=False)
    for a, h, t in [(ax[0][0], hist, "LSTM")] + ([(ax[0][1], hist_rnn, "SimpleRNN")] if with_rnn else []):
        a.plot(h["loss"], label="train", color=C_PM); a.plot(h["val_loss"], label="validation", color=C_PRED)
        a.set(title=f"{t} ({name}{', next 24 h' if 'pm25' not in targs else ''}) - learning curve", xlabel="Epoch", ylabel="MSE (standardised)"); a.legend()
    savefig(f"fig_lstm_loss_{name.lower()}{'_24h' if 'pm25' not in targs else ''}.png")

    pr_t = pred_df[pred_df.split == "test"].set_index("datetime")
    if "pm25" not in targs:
        next_day_figure(pr_t, test, name)
        comparison_figure(comp, targs, name, "24h")
        return lstm, meta, res, pred_df
    t_peak = pr_t["pm25_true"].idxmax()
    w = pr_t.loc[t_peak - pd.Timedelta(days=7): t_peak + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for a, c, col, u in [(ax[0], "pm25", C_PM, "ug/m3"), (ax[1], "no2", C_NO2, unit_no2)]:
        a.plot(w.index, w[c + "_true"], color=col, lw=1.2, label="Measured")
        a.plot(w.index, w[c + "_pred"], color=C_PRED, lw=1.0, ls="--", label="LSTM forecast (t+1 h)")
        a.axhline(peaks[c]["threshold_p90_train"], color=C_GREY, ls=":", lw=1, label="Peak threshold (P90 train)")
        a.set_ylabel(f"{c.upper().replace('PM25', 'PM2.5')} ({u})"); a.legend(loc="upper right", fontsize=8)
    ax[0].set_title(f"{name} - 1-hour forecast over 14 test days (around the PM2.5 maximum)")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    savefig(f"fig_lstm_test_window_{name.lower()}.png")

    comparison_figure(comp, targs, name, "1h")
    if with_rnn:
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for a, i, c, col, u in [(ax[0], 0, "PM2.5", C_PM, "ug/m3"), (ax[1], 1, "NO2", C_NO2, unit_no2)]:
            a.scatter(y_true[:, i], preds["LSTM"][:, i], s=3, alpha=0.3, color=col)
            m = max(y_true[:, i].max(), preds["LSTM"][:, i].max())
            a.plot([0, m], [0, m], color="k", lw=0.8)
            a.set(xlabel=f"Measured {c} ({u})", ylabel=f"Forecast {c} ({u})", title="Test: forecast vs measured (t+1 h)")
        savefig(f"fig_lstm_scatter_{name.lower()}.png")
    return lstm, meta, res, pred_df


def out_of_fold_forecasts(train, val, feats, targs, meta, n_folds: int = 5) -> pd.DataFrame:
    """Next-day forecasts for the TRAINING period that are out-of-sample: the
    training period is cut into 5 consecutive blocks, and each block is
    forecast by an LSTM trained on the 4 other blocks. The logistic regression
    can then learn from 3.5 years of forecasts without using in-sample values."""
    sc, mu, sd, W = meta["scaler"], meta["target_mean"], meta["target_std"], meta["window"]

    def scaled(part):
        s = part.copy()
        s[feats] = sc.transform(part[feats])
        for i, c in enumerate(targs):
            s["y_" + c] = (part[c] - mu[i]) / sd[i]
        return s

    yc = ["y_" + c for c in targs]
    X, y, idx = make_sequences(scaled(train), feats, yc, W)
    Xva, yva, _ = make_sequences(scaled(val), feats, yc, W)
    fold = np.minimum((np.arange(len(X)) * n_folds) // len(X), n_folds - 1)
    out = np.zeros((len(X), len(targs)))
    for k in range(n_folds):
        m = build_lstm(W, len(feats), len(targs))
        train_model(m, X[fold != k], y[fold != k], Xva, yva)
        out[fold == k] = predict_original_scale(m, X[fold == k], mu, sd)
    f = pd.DataFrame({"datetime": idx, "origin_time": idx - pd.Timedelta(hours=config.LSTM_HORIZON), "split": "train"})
    for i, c in enumerate(targs):
        f[c + "_true"], f[c + "_pred"] = train.loc[idx, c].values, out[:, i]
    return f


def run_minneapolis() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_full_dataset()
    train, val, test, cuts = chronological_split(df)
    m1, meta1, res1, p1 = lstm_experiment(train, val, test, config.LSTM_FEATURES, config.LSTM_TARGETS,
                                          "Minneapolis", "ppb", True)
    m24, meta24, res24, p24 = lstm_experiment(train, val, test, config.LSTM_FEATURES, config.LSTM_TARGETS_24H,
                                              "Minneapolis", "ppb", False)
    m1.save(config.LSTM_MODEL_FILE); joblib.dump(meta1, config.LSTM_META_FILE)
    m24.save(config.LSTM_24H_MODEL_FILE); joblib.dump(meta24, config.LSTM_24H_META_FILE)
    keys = ["datetime", "origin_time", "split"]
    p24 = pd.concat([out_of_fold_forecasts(train, val, config.LSTM_FEATURES, config.LSTM_TARGETS_24H, meta24), p24],
                    ignore_index=True)
    preds = p1.merge(p24, on=keys, how="outer")
    preds.to_csv(config.PREDICTIONS_FILE, index=False)     # used by the logistic regression
    update_json(config.METRICS_FILE, {"study_site": config.STUDY_SITE, "period": [str(df.index.min()), str(df.index.max())],
                                      "n_hours": int(len(df)), "splits": cuts, "lstm": res1, "lstm_24h": res24})


def run_delhi() -> None:
    delhi = load_delhi_dataset()
    dtr, dva, dte, dcuts = chronological_split(delhi)
    lstm_d, _, res_d, _ = lstm_experiment(dtr, dva, dte, config.LSTM_FEATURES_DELHI, config.LSTM_TARGETS_DELHI,
                                          "Delhi", "ug/m3", False)
    res_d["splits"] = dcuts
    lstm_d.save(config.LSTM_DELHI_FILE)
    update_json(config.METRICS_FILE, {"lstm_delhi": res_d})


def main() -> None:
    run_minneapolis()
    run_delhi()
    print("LSTM: results saved in", config.METRICS_FILE)


if __name__ == "__main__":
    main()
