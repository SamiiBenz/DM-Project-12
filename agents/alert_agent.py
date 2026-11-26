"""
Agent 3 - Health Alert Agent (Logistic Regression)

Role: estimate the probability that TOMORROW's air quality will be
"Poor" or worse (Indian AQI > 200) and turn it into a health-alert level.

Inputs: today's measured pollutants + the LSTM forecast for tomorrow
(so this agent consumes the output of the Forecasting Agent).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_utils import MODEL_DIR

FEATURES = ["PM2.5", "NO2", "NOx", "CO", "SO2", "O3",
            "PM2.5_fc", "NO2_fc", "doy_sin", "doy_cos"]
LOG_FEATS = ["PM2.5", "NO2", "NOx", "CO", "SO2", "O3", "PM2.5_fc", "NO2_fc"]

LEVELS = [
    (0, "Level 0 - Normal", "Air quality acceptable. No action."),
    (1, "Level 1 - Advisory", "Sensitive groups (children, elderly, asthma/heart patients) "
                               "should reduce prolonged outdoor effort."),
    (2, "Level 2 - Health alert", "Everyone should limit outdoor activity; sensitive groups "
                                   "stay indoors. Traffic restrictions recommended."),
    (3, "Level 3 - Emergency", "Severe pollution expected. Avoid all outdoor activity; "
                                "strong traffic restrictions; schools may switch to remote."),
]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].astype(float).copy()
    x[LOG_FEATS] = np.log1p(np.clip(x[LOG_FEATS], 0, None))
    return x


class AlertAgent:
    name = "Health Alert Agent (Logistic Regression)"

    def __init__(self):
        self.model = Pipeline([("scale", StandardScaler()),
                               ("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))])

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.model.fit(_prep(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_prep(df))[:, 1]

    @staticmethod
    def level(prob: float, pm25_fc: float) -> int:
        if pm25_fc > 250:          # "Severe" band of the Indian AQI for PM2.5
            return 3
        if prob >= 0.6:
            return 2
        if prob >= 0.3:
            return 1
        return 0

    def assess(self, today: dict, forecast_pm25: float, forecast_no2: float, date) -> dict:
        d = pd.Timestamp(date)
        doy = d.dayofyear
        row = {**{k: float(today[k]) for k in ["PM2.5", "NO2", "NOx", "CO", "SO2", "O3"]},
               "PM2.5_fc": forecast_pm25, "NO2_fc": forecast_no2,
               "doy_sin": np.sin(2 * np.pi * doy / 365.25),
               "doy_cos": np.cos(2 * np.pi * doy / 365.25)}
        p = float(self.predict_proba(pd.DataFrame([row]))[0])
        lv = self.level(p, forecast_pm25)
        return {"agent": self.name, "prob_poor_or_worse": round(p, 3),
                "level": lv, "level_name": LEVELS[lv][1], "advice": LEVELS[lv][2]}

    def coefficients(self) -> dict:
        return dict(zip(FEATURES, map(float, self.model.named_steps["lr"].coef_[0])))

    def save(self, d=MODEL_DIR):
        joblib.dump(self, d / "alert_agent.joblib")

    @staticmethod
    def load(d=MODEL_DIR):
        return joblib.load(d / "alert_agent.joblib")
