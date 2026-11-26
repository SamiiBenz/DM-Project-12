"""
Agent 4 - Coordinator Agent (rule-based orchestration)

Runs the pipeline and makes the final decision:

    measurements --> [Forecasting Agent] --forecast--> [Health Alert Agent]
                                   \\                         |
                                    \\                 alert level
                                     v                        v
                          [Traffic Correlation Agent] --> [Coordinator] --> restriction plan

Every exchange is stored as a message (sender, receiver, content) so the
interface can show how the agents talk to each other.
"""
from dataclasses import dataclass, field

import pandas as pd

from .alert_agent import AlertAgent
from .data_utils import MODEL_DIR, POLLUTANTS
from .forecast_agent import ForecastAgent
from .traffic_agent import MEASURES, TrafficAgent

TARGET_PM25 = 90.0     # upper limit of "Moderate" (Indian AQI) - goal of the measures
ESCALATION = ["peak_restriction", "odd_even", "private_ban"]
MAX_MEASURE = {0: None, 1: "peak_restriction", 2: "odd_even", 3: "private_ban"}


@dataclass
class Message:
    sender: str
    receiver: str
    content: dict = field(default_factory=dict)


class Coordinator:
    name = "Coordinator Agent"

    def __init__(self, forecaster, traffic, alert):
        self.forecaster, self.traffic, self.alert = forecaster, traffic, alert
        self.log = []

    @classmethod
    def load(cls, d=MODEL_DIR):
        return cls(ForecastAgent.load(d), TrafficAgent.load(d), AlertAgent.load(d))

    def _send(self, s, r, c):
        self.log.append(Message(s, r, c))

    def run(self, history: pd.DataFrame, city_ctx=None) -> dict:
        """history: >= 14 days (Date + pollutant columns). Last row = today."""
        self.log = []
        history = history.sort_values("Date").reset_index(drop=True)
        today = history.iloc[-1]
        today_vals = {k: float(today[k]) for k in POLLUTANTS}
        self._send("Environment", self.forecaster.name,
                   {"days_of_history": len(history), "today": str(pd.Timestamp(today["Date"]).date())})

        fc = self.forecaster.forecast(history)
        d1 = fc["forecast"][0]
        self._send(self.forecaster.name, self.alert.name, {"tomorrow": d1})
        self._send(self.forecaster.name, self.traffic.name, {"tomorrow": d1})

        al = self.alert.assess(today_vals, d1["PM2.5"], d1["NO2"], d1["date"])
        self._send(self.alert.name, self.name, al)

        # tomorrow's NOx is scaled with the NO2 forecast (NO2 is part of NOx)
        nox_tomorrow = today_vals["NOx"] * d1["NO2"] / max(today_vals["NO2"], 1e-6)
        tr = self.traffic.analyse(d1["PM2.5"], d1["NO2"], nox_tomorrow, ctx=city_ctx)
        self._send(self.traffic.name, self.name, tr)

        decision = self.decide(al, tr, d1)
        self._send(self.name, "City authorities", decision)
        return {"forecast": fc, "alert": al, "traffic": tr, "decision": decision,
                "messages": [m.__dict__ for m in self.log]}

    @staticmethod
    def decide(alert: dict, traffic: dict, d1: dict) -> dict:
        lv = alert["level"]
        cap = MAX_MEASURE[lv]
        if cap is None:
            return {"measure": "none", "label": MEASURES["none"]["label"],
                    "reason": "No alert: forecast is below the alert thresholds.",
                    "expected": traffic["measures"]["none"], "advice": alert["advice"]}
        allowed = ESCALATION[:ESCALATION.index(cap) + 1]
        if lv == 1:
            chosen, reason = cap, "Advisory level: light, voluntary-style restriction."
        else:
            chosen = None
            for m in allowed:      # lightest measure that reaches the target
                if traffic["measures"][m]["PM2.5_after"] <= TARGET_PM25:
                    chosen = m
                    reason = (f"Lightest measure that brings forecast PM2.5 to "
                              f"<= {TARGET_PM25:.0f} ug/m3.")
                    break
            if chosen is None:
                chosen = cap
                reason = (f"No allowed measure brings PM2.5 below {TARGET_PM25:.0f} ug/m3 "
                          f"(traffic explains only part of PM2.5): strongest measure for "
                          f"this level applied, plus health protection advice.")
        return {"measure": chosen, "label": MEASURES[chosen]["label"], "reason": reason,
                "expected": traffic["measures"][chosen], "advice": alert["advice"],
                "forecast_PM2.5": d1["PM2.5"]}
