"""
multi_agent/agents/prediction_agent.py - Agent 3: LSTM forecast
===============================================================
Part: LSTM forecasting (BOUCHATAL Zakaria) - uses the model of lstm/

Listens to: FEATURES_READY     Sends: FORECAST
- loads the two trained LSTMs (saved_models/lstm_minneapolis_1h.keras and
  lstm_minneapolis_24h.keras);
- forecasts PM2.5 and NO2 at t+1 h (next-hour model), and the mean PM2.5 /
  maximum NO2 of the next 24 hours (next-day model);
- computes the trend (slope over 6 h) and flags a possible peak at t+1 h
  (forecast above the 90th percentile of the training period);
- turns the 24-hour forecast into a risk level (EPA/WHO thresholds).
"""
from __future__ import annotations

import os

import joblib
import numpy as np

import config
from logistic_regression.risk_classes import risk_class
from lstm.lstm_model import predict_original_scale
from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class PollutionPredictionAgent(BaseAgent):
    subscriptions = (MessageType.FEATURES_READY,)
    description = "Forecasts PM2.5 and NO2 (next hour and next 24 h) with the LSTM, trend and peaks."

    def __init__(self, bus) -> None:
        super().__init__("PollutionPredictionAgent", bus)
        self.models = None

    def _load(self):
        if self.models is None:
            import tensorflow as tf
            self.models = [(tf.keras.models.load_model(f), joblib.load(m)) for f, m in
                           ((config.LSTM_MODEL_FILE, config.LSTM_META_FILE),
                            (config.LSTM_24H_MODEL_FILE, config.LSTM_24H_META_FILE))]
            self.meta = self.models[0][1]

    def handle(self, message: Message) -> None:
        self._load()
        p = message.payload
        win = p["window_df"]
        pred = {}
        for model, meta in self.models:          # each model uses its own scaler (fitted on the training period)
            X = meta["scaler"].transform(win[meta["features"]]).astype("float32")[np.newaxis]
            pred.update(zip(meta["targets"], predict_original_scale(model, X, meta["target_mean"], meta["target_std"])[0]))
        trend = {c: float(np.polyfit(range(6), win[c].tail(6).to_numpy(), 1)[0]) for c in ("pm25", "no2")}
        thr = self.meta["peak_thresholds"]
        peaks = {"pm25": bool(pred["pm25"] > thr["pm25"]), "no2": bool(pred["no2"] > thr["no2"])}
        out = {"pm25_pred": float(pred["pm25"]), "no2_pred": float(pred["no2"]),
               "pm25_next24_pred": float(pred["pm25_fwd24"]), "no2_next24max_pred": float(pred["no2_fwd24max"]),
               "trend_per_hour": trend, "peak_flags": peaks, "peak_detected": any(peaks.values()),
               "peak_thresholds": thr,
               "forecast_level": risk_class(float(pred["pm25_fwd24"]), float(pred["no2_fwd24max"])),
               "actual": p.get("actual", {})}
        self.last_output = out
        self.send(MessageType.FORECAST, out, message.correlation_id, message.data_time)
