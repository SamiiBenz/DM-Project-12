"""
logistic_regression/logistic_model.py - Multinomial logistic regression (alerts)
================================================================================
Part: logistic regression and health alerts (HASSINE Imane)

For each class k (Low, Moderate, High):
    P(y = k | x) = exp(w_k.x + b_k) / sum_j exp(w_j.x + b_j)    (softmax)
The predicted class is the one with the highest probability; an ALERT is
issued when P(High) is above a threshold.

class_weight="balanced" compensates for the imbalance (few "High" hours).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = ["pm25", "no2", "pm25_24h", "no2_24hmax", "no2_3h", "traffic_k", "temp_c",
                 "rain_1h", "snow_1h", "hour_sin", "hour_cos", "is_weekend"]
FORECAST_FEATURES = ["pm25_next24_pred", "no2_next24max_pred"]
DELHI_FEATURES = ["pm25", "no2", "pm25_24h", "no2_3h", "hour_sin", "hour_cos",
                  "dow_sin", "dow_cos", "month_sin", "month_cos"]


def build_logistic() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))])


def fit(df: pd.DataFrame, features: list[str], target: str = "risk_next24") -> Pipeline:
    d = df[features + [target]].dropna()
    d = d[d[target] >= 0]
    model = build_logistic()
    model.fit(d[features], d[target].astype(int))
    return model


def p_high(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Probability of the highest class (High, or 'Poor' for the binary Delhi model)."""
    return model.predict_proba(X)[:, list(model.classes_).index(max(model.classes_))]


def choose_alert_threshold(model: Pipeline, val: pd.DataFrame, features: list[str],
                           target: str = "risk_next24", min_recall: float = 0.8) -> float:
    """Largest threshold on P(High) that keeps a recall >= min_recall on the
    validation period (never on the test period)."""
    d = val[features + [target]].dropna()
    d = d[d[target] >= 0]
    top = max(model.classes_)
    if (d[target] == top).sum() == 0:
        return 0.5
    p = p_high(model, d[features])
    y = (d[target] == top).to_numpy()
    best = 0.05
    for t in np.arange(0.05, 0.96, 0.01):
        if (p[y] >= t).mean() >= min_recall:
            best = float(t)
    return round(best, 2)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises F1 on the validation period."""
    best, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        a = p >= t
        tp = (a & y).sum()
        f1 = 2 * tp / max(a.sum() + y.sum(), 1)
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return round(best, 2)


def alert_message(p: float, threshold: float) -> str | None:
    """INFORMATIVE health alert issued when P(High) >= threshold."""
    if p < threshold:
        return None
    return (f"INFORMATIVE ALERT: probability of a high-risk day in the next 24 hours = {p:.0%}. "
            "Environmental information, not a medical diagnosis.")
