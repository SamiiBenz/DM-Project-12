"""
multi_agent/agents/risk_agent.py - Agent 5: risk classification and alerts
==========================================================================
Part: logistic regression and health alerts (HASSINE Imane) - uses logistic_regression/

Listens to: FEATURES_READY AND FORECAST     Sends: RISK_ASSESSMENT
The agent waits for BOTH messages of the same cycle (same correlation_id):
its inputs combine the current observations (Agent 2) and the LSTM
forecasts of the next 24 hours (Agent 3). This is where the time-series
forecast (LSTM) feeds the classification (logistic regression).
"""
from __future__ import annotations

import joblib
import pandas as pd

import config
from logistic_regression.logistic_model import alert_message
from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType


class RiskClassificationAgent(BaseAgent):
    subscriptions = (MessageType.FEATURES_READY, MessageType.FORECAST)
    description = "Classifies the risk of the next 24 h (Low/Moderate/High) and issues alerts."

    def __init__(self, bus) -> None:
        super().__init__("RiskClassificationAgent", bus)
        self.bundle = None
        self._pending: dict[str, dict] = {}

    def handle(self, message: Message) -> None:
        slot = self._pending.setdefault(message.correlation_id, {})
        slot[message.msg_type] = message.payload
        if not {MessageType.FEATURES_READY, MessageType.FORECAST} <= slot.keys():
            return  # wait for the other message
        del self._pending[message.correlation_id]
        if self.bundle is None:
            self.bundle = joblib.load(config.LOGISTIC_MODELS_FILE)
        cur = dict(slot[MessageType.FEATURES_READY]["current"])
        fc = slot[MessageType.FORECAST]
        cur["pm25_next24_pred"], cur["no2_next24max_pred"] = fc["pm25_next24_pred"], fc["no2_next24max_pred"]
        feats = self.bundle["system_features"]
        x = pd.DataFrame([{f: cur[f] for f in feats}])
        if x.isna().any().any():
            raise ValueError("Missing inputs for the classification: " + ", ".join(x.columns[x.isna().any()]))
        model = self.bundle["system"]
        proba = dict(zip([int(c) for c in model.classes_], model.predict_proba(x)[0]))
        probs = {config.RISK_LABELS[k]: float(proba.get(k, 0.0)) for k in range(3)}
        predicted = int(max(proba, key=proba.get))
        thr = self.bundle["alert_threshold_system"]
        alert = probs["High"] >= thr
        out = {"probabilities": probs, "predicted_level": predicted,
               "predicted_label": config.RISK_LABELS[predicted],
               "observed_level": int(cur["risk"]), "pm25_24h": float(cur["pm25_24h"]),
               "no2_24hmax": float(cur["no2_24hmax"]), "alert": bool(alert), "alert_threshold": thr,
               "alert_message": alert_message(probs["High"], thr)}
        self.last_output = out
        self.send(MessageType.RISK_ASSESSMENT, out, message.correlation_id, message.data_time)
