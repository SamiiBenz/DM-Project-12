"""
multi_agent/system.py - Assembling and running the multi-agent system
=====================================================================
Shared work (BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane)

6 agents, each subscribed to its messages:

  START -> [1 Collection] - DATA_READY -> [2 Processing] - FEATURES_READY -+-> [3 Forecast, LSTM] - FORECAST -+
                                                                          +-> [4 Traffic, linear reg.]      |
                                                                          +-> [5 Risk, logistic reg.] <-----+
  [3] FORECAST + [4] TRAFFIC_IMPACT + [5] RISK_ASSESSMENT -> [6 Coordination] - ASSESSMENT -> system / dashboard

`run_cycle(t, scenario)` publishes START for a HISTORICAL hour t, lets the bus
deliver the messages, then returns the assessment, the state of the agents
and the message log of the cycle (used by the dashboard and the demo).
"""
from __future__ import annotations

import uuid

import numpy as np
import pandas as pd

from multi_agent.agents.coordination_agent import CoordinationAgent
from multi_agent.agents.data_collection_agent import DataCollectionAgent
from multi_agent.agents.data_processing_agent import DataProcessingAgent
from multi_agent.agents.prediction_agent import PollutionPredictionAgent
from multi_agent.agents.risk_agent import RiskClassificationAgent
from multi_agent.agents.traffic_agent import TrafficAnalysisAgent
from multi_agent.communication import Message, MessageBus, MessageType
from multi_agent.scenarios import Scenario


def to_json(obj):
    """Makes the agents' outputs serialisable (numpy, NaN, enums)."""
    if isinstance(obj, dict):
        return {str(getattr(k, "value", k)): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class MultiAgentSystem:
    name = "System"

    def __init__(self) -> None:
        self.bus = MessageBus()
        self.collector = DataCollectionAgent(self.bus)
        self.processor = DataProcessingAgent(self.bus)
        self.predictor = PollutionPredictionAgent(self.bus)
        self.traffic = TrafficAnalysisAgent(self.bus)
        self.risk = RiskClassificationAgent(self.bus)
        self.coordinator = CoordinationAgent(self.bus)
        self.agents = [self.collector, self.processor, self.predictor, self.traffic, self.risk, self.coordinator]
        self._assessments: dict[str, dict] = {}
        self.bus.subscribe(MessageType.ASSESSMENT, self)     # the system receives the final assessment

    def receive(self, message: Message) -> None:
        self._assessments[message.correlation_id] = message.payload

    def run_cycle(self, t: str | pd.Timestamp, scenario: Scenario | None = None) -> dict:
        cid = "run-" + uuid.uuid4().hex[:6]
        sc = scenario or Scenario()
        self.bus.publish(Message("User", MessageType.START, {"scenario": sc}, cid, str(pd.Timestamp(t))))
        self.bus.run()
        if cid not in self._assessments:
            raise RuntimeError("The cycle produced no assessment (see the logs)")
        return {"correlation_id": cid, "data_time": str(pd.Timestamp(t)), "scenario": sc.to_dict(),
                "note": "Analysis of a HISTORICAL situation (EPA / UCI data), not real time.",
                "assessment": to_json(self._assessments.pop(cid)),
                "agents": [a.info() | {"last_output": to_json(a.last_output)} for a in self.agents],
                "messages": [m.summary() for m in self.bus.log if m.correlation_id == cid]}
