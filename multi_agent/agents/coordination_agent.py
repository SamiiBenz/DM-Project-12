"""
multi_agent/agents/coordination_agent.py - Agent 6: coordination and decision
=============================================================================
Part: decision and demonstration (HASSINE Imane)

Listens to: FORECAST, TRAFFIC_IMPACT, RISK_ASSESSMENT, ERROR
Sends:      ASSESSMENT
The coordinator gathers the results of one cycle. As soon as the three
analysis agents have answered (or an error prevents it), it applies the
decision rules of multi_agent/rules.py and publishes the final assessment.
"""
from __future__ import annotations

from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType
from multi_agent.rules import decide

EXPECTED = {MessageType.FORECAST, MessageType.TRAFFIC_IMPACT, MessageType.RISK_ASSESSMENT}


class CoordinationAgent(BaseAgent):
    subscriptions = (MessageType.FORECAST, MessageType.TRAFFIC_IMPACT,
                     MessageType.RISK_ASSESSMENT, MessageType.ERROR)
    description = "Combines the analyses, applies the decision rules, produces the overall assessment."

    def __init__(self, bus) -> None:
        super().__init__("CoordinationAgent", bus)
        self._inbox: dict[str, dict] = {}

    def handle(self, message: Message) -> None:
        box = self._inbox.setdefault(message.correlation_id, {"errors": []})
        if message.msg_type == MessageType.ERROR:
            box["errors"].append(message.payload)
        else:
            box[message.msg_type] = message.payload
        received = EXPECTED & box.keys()
        # An agent in error will not answer: decide with what is available.
        # (an error in agent 2 prevents all 3 analyses -> immediate decision)
        missing = EXPECTED - received
        blocked = {e["agent"] for e in box["errors"]}
        if missing and not blocked:
            return
        if missing and blocked and not self._all_missing_explained(missing, blocked):
            return
        decision = decide(box.get(MessageType.FORECAST), box.get(MessageType.TRAFFIC_IMPACT),
                          box.get(MessageType.RISK_ASSESSMENT), box["errors"])
        decision["inputs"] = {k.value: v for k, v in box.items() if isinstance(k, MessageType)}
        del self._inbox[message.correlation_id]
        self.last_output = {k: v for k, v in decision.items() if k != "inputs"}
        self.send(MessageType.ASSESSMENT, decision, message.correlation_id, message.data_time)

    @staticmethod
    def _all_missing_explained(missing, blocked) -> bool:
        upstream = {"DataCollectionAgent", "DataProcessingAgent"}
        if blocked & upstream:
            return True
        producer = {MessageType.FORECAST: "PollutionPredictionAgent",
                    MessageType.TRAFFIC_IMPACT: "TrafficAnalysisAgent",
                    MessageType.RISK_ASSESSMENT: "RiskClassificationAgent"}
        # if the LSTM fails, the risk agent (which waits for it) will not answer either
        if "PollutionPredictionAgent" in blocked:
            blocked = blocked | {"RiskClassificationAgent"}
        return all(producer[m] in blocked for m in missing)
