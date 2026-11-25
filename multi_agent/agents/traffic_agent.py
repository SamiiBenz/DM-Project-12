"""
multi_agent/agents/traffic_agent.py - Agent 4: traffic / pollution analysis
===========================================================================
Part: data preparation and linear regression (BENZETTA Sami) - uses linear_regression/

Listens to: FEATURES_READY     Sends: TRAFFIC_IMPACT
Uses the trained MULTIPLE linear regressions (weather and calendar controls) to:
- give the estimated effect of +1,000 vehicles/h on NO2 and PM2.5, its
  p-value and its confidence interval;
- estimate the contribution of the current traffic and, in a scenario, the
  expected change due to the traffic change (dy = b x dtraffic).
"""
from __future__ import annotations

import joblib
import pandas as pd

import config
from linear_regression.linear_model import MULTI_FEATURES
from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType


class TrafficAnalysisAgent(BaseAgent):
    subscriptions = (MessageType.FEATURES_READY,)
    description = "Quantifies the statistical influence of traffic on NO2 and PM2.5 (linear regression)."

    def __init__(self, bus) -> None:
        super().__init__("TrafficAnalysisAgent", bus)
        self.bundle = None

    def handle(self, message: Message) -> None:
        if self.bundle is None:
            self.bundle = joblib.load(config.LINEAR_MODELS_FILE)
        summary = self.bundle["summary"]["targets"]
        cur = message.payload["current"]
        sc = message.payload["scenario"]
        traffic_k = cur["traffic_k"]
        base_traffic_k = traffic_k / sc.traffic_factor if sc.traffic_factor else traffic_k
        out = {"traffic_volume": cur["traffic_volume"], "scenario_traffic_factor": sc.traffic_factor}
        for t in ("no2", "pm25"):
            c = summary[t]["multiple"]["coefficients"]["traffic_k"]
            model = self.bundle["models"][f"{t}_multiple"]
            x = pd.DataFrame([{f: cur[f] for f in MULTI_FEATURES}])
            out[t] = {"coef_per_1000": c["coef"], "p_value": c["p_value"],
                      "ci95": [c["ci_low"], c["ci_high"]], "unit": summary[t]["unit"],
                      "significant_positive": bool(c["p_value"] < 0.05 and c["coef"] > 0),
                      "traffic_contribution": c["coef"] * traffic_k,
                      "scenario_delta": c["coef"] * (traffic_k - base_traffic_k),
                      "r2_train_multiple": summary[t]["multiple"]["r2_train"],
                      "lr_estimate": None if x.isna().any().any() else float(model.predict(x)[0])}
        self.last_output = out
        self.send(MessageType.TRAFFIC_IMPACT, out, message.correlation_id, message.data_time)
