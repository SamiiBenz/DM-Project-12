"""
linear_regression/train_linear.py - Linear regression traffic -> pollution
==========================================================================
Part: data preparation and linear regression (BENZETTA Sami)    python main.py train-linear

Models (A) traffic only and (B) traffic + weather + calendar, for NO2 and PM2.5;
coefficients, p-values and 95 % confidence intervals (HAC errors); evaluation
on the test period; figures.
-> saved_models/linear_regression.joblib (used by the traffic agent)
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from common.dataset import load_full_dataset  # noqa: E402
from common.eda import save as savefig  # noqa: E402
from common.metrics import regression_metrics  # noqa: E402
from common.results import update_json  # noqa: E402
from common.split import chronological_split  # noqa: E402
from linear_regression import linear_model  # noqa: E402

C_PM, C_NO2, C_PRED, C_GREY = "#1f5f8b", "#c0392b", "#e67e22", "#7f8c8d"


def run_linear(train, test, results):
    out, models = {"targets": {}}, {}
    for target, unit in [("no2", "ppb"), ("pm25", "ug/m3")]:
        out["targets"][target] = {"unit": unit}
        for kind, feats in [("simple", linear_model.SIMPLE_FEATURES), ("multiple", linear_model.MULTI_FEATURES)]:
            res, table = linear_model.fit_ols(train, target, feats)
            sk = linear_model.fit_sklearn(train, target, feats)
            idx, pred = linear_model.predict(sk, test.dropna(subset=[target]), feats)
            out["targets"][target][kind] = {
                "features": feats, "n_train": int(res.nobs), "r2_train": float(res.rsquared),
                "test": regression_metrics(test.loc[idx, target], pred),
                "coefficients": {k: {kk: float(vv) for kk, vv in row.items()} for k, row in table.iterrows()}}
            models[f"{target}_{kind}"] = sk
    results["linear"] = out
    joblib.dump({"models": models, "summary": out}, config.LINEAR_MODELS_FILE)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    dd = train[["traffic_k", "no2", "pm25"]].dropna().sample(6000, random_state=0)
    for a, t, col, u in [(ax[0], "no2", C_NO2, "ppb"), (ax[1], "pm25", C_PM, "ug/m3")]:
        a.scatter(dd["traffic_k"], dd[t], s=3, alpha=0.25, color=col)
        c = out["targets"][t]["simple"]["coefficients"]
        xs = np.linspace(0, dd["traffic_k"].max(), 50)
        a.plot(xs, c["const"]["coef"] + c["traffic_k"]["coef"] * xs, color="k", lw=1.5,
               label=f"y = {c['const']['coef']:.2f} + {c['traffic_k']['coef']:.2f}x")
        a.set(xlabel="Traffic (thousands of vehicles / h)", ylabel=f"{t.upper().replace('PM25', 'PM2.5')} ({u})",
              title=f"Simple regression - train R2 = {out['targets'][t]['simple']['r2_train']:.3f}")
        a.legend(fontsize=8)
    savefig("fig_linear_scatter.png")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, t in [(ax[0], "no2"), (ax[1], "pm25")]:
        co = out["targets"][t]["multiple"]["coefficients"]
        names = [k for k in co if k != "const"]
        a.barh(names, [co[k]["coef"] for k in names], xerr=[co[k]["coef"] - co[k]["ci_low"] for k in names],
               color=[C_PRED if co[k]["p_value"] < 0.05 else C_GREY for k in names])
        a.axvline(0, color="k", lw=0.8)
        a.set(title=f"Coefficients - {t.upper().replace('PM25', 'PM2.5')} (95 % CI, HAC)", xlabel="Effect on the concentration")
    savefig("fig_linear_coefficients.png")


def main() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train, _, test, _ = chronological_split(load_full_dataset())
    results = {}
    run_linear(train, test, results)
    update_json(config.METRICS_FILE, results)
    print("Linear regression: results saved in", config.METRICS_FILE)


if __name__ == "__main__":
    main()
