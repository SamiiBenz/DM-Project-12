"""Tests - multi-agent system (shared work): communication, coordinator rules,
each agent on the real data and full integration."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from multi_agent.base_agent import BaseAgent  # noqa: E402
from multi_agent.communication import Message, MessageBus, MessageType  # noqa: E402
from multi_agent.rules import decide  # noqa: E402


# ---------------- communication ----------------
class Echo(BaseAgent):
    subscriptions = (MessageType.START,)

    def handle(self, m):
        self.send(MessageType.DATA_READY, {"x": 1}, m.correlation_id)


class Broken(BaseAgent):
    subscriptions = (MessageType.START,)

    def handle(self, m):
        raise RuntimeError("simulated failure")


class Sink(BaseAgent):
    subscriptions = (MessageType.DATA_READY, MessageType.ERROR)

    def __init__(self, bus):
        super().__init__("Sink", bus)
        self.got = []

    def handle(self, m):
        self.got.append(m.msg_type)


def test_publish_subscribe_and_log():
    bus = MessageBus()
    Echo("Echo", bus)
    sink = Sink(bus)
    bus.publish(Message("t", MessageType.START, {}, "c1"))
    assert bus.run() == 2 and sink.got == [MessageType.DATA_READY]


def test_agent_failure_becomes_error_message():
    bus = MessageBus()
    b = Broken("Broken", bus)
    sink = Sink(bus)
    bus.publish(Message("t", MessageType.START, {}, "c2"))
    bus.run()
    assert b.status == "error" and sink.got == [MessageType.ERROR]


# ---------------- coordinator rules ----------------
FC = lambda lv, pk=False, no2=20.0, pm=5.0: {"forecast_level": lv, "peak_detected": pk, "pm25_pred": pm,  # noqa: E731
                                             "no2_pred": no2, "pm25_next24_pred": pm, "no2_next24max_pred": no2}
RK = lambda o, p, no2=20.0, pm=5.0: {"observed_level": o, "predicted_level": p, "no2_24hmax": no2, "pm25_24h": pm}  # noqa: E731
SIG = {"no2": {"significant_positive": True, "coef_per_1000": 0.75, "unit": "ppb"}, "pm25": {"significant_positive": False}}
NS = {"no2": {"significant_positive": False}, "pm25": {"significant_positive": False}}


def test_r1_precaution_and_r2_confidence():
    d = decide(FC(2), NS, RK(0, 1), [])
    assert d["level"] == 2 and d["confidence"] == "low"
    assert decide(FC(0), NS, RK(0, 0), [])["confidence"] == "high"


def test_r3_traffic_only_if_significant_for_responsible_pollutant():
    has = lambda d: any("road traffic" in r["action"] for r in d["recommendations"])  # noqa: E731
    # NO2 episode + significant effect on NO2 -> traffic recommendation
    assert has(decide(FC(2, no2=120), SIG, RK(2, 2, no2=120), []))
    # same episode but effect not significant -> no recommendation
    assert not has(decide(FC(2, no2=120), NS, RK(2, 2, no2=120), []))
    # PM2.5 episode only: traffic has no significant effect on PM2.5 -> no recommendation
    assert not has(decide(FC(2, pm=30), SIG, RK(2, 2, pm=30), []))


def test_r4_anticipation_and_partial():
    assert any("Anticipate" in r["action"] for r in decide(FC(0, True), NS, RK(0, 0), [])["recommendations"])
    assert decide(FC(1), None, RK(1, 1), [{"agent": "TrafficAnalysisAgent", "error": "x"}])["confidence"] == "partial"


# ---------------- agents and integration (real data + models) ----------------
READY = all(p.exists() for p in [config.EPA_PM25_FILE, config.EPA_NO2_FILE, config.TRAFFIC_FILE, config.LSTM_MODEL_FILE,
                                 config.LSTM_24H_MODEL_FILE, config.LINEAR_MODELS_FILE, config.LOGISTIC_MODELS_FILE])
need = pytest.mark.skipif(not READY, reason="data or models missing (python main.py train)")
T = "2018-03-06 08:00"


@pytest.fixture(scope="module")
def system():
    from multi_agent.system import MultiAgentSystem
    return MultiAgentSystem()


@pytest.fixture(scope="module")
def run(system):
    return system.run_cycle(T)


@need
def test_message_sequence(run):
    types = [m["msg_type"] for m in run["messages"]]
    assert types[:3] == ["START", "DATA_READY", "FEATURES_READY"] and types[-1] == "ASSESSMENT"
    assert types.index("RISK_ASSESSMENT") > types.index("FORECAST") and len(types) == 7


@need
def test_all_agents_done(run):
    assert all(a["status"] == "done" for a in run["agents"]) and len(run["agents"]) == 6


@need
def test_each_agent_output(system, run):
    assert system.collector.last_output["traffic_rows"] == 48204
    assert system.predictor.last_output["pm25_pred"] >= 0 and system.predictor.last_output["pm25_next24_pred"] >= 0
    assert 0 <= system.traffic.last_output["no2"]["p_value"] <= 1
    assert abs(sum(system.risk.last_output["probabilities"].values()) - 1) < 1e-6


@need
def test_simulated_scenario_is_flagged(system):
    from multi_agent.scenarios import PRESETS
    r = system.run_cycle(T, PRESETS["severe_episode"])
    assert r["scenario"]["is_simulated"] and r["assessment"]["level"] == 2


@need
def test_no2_scenario_raises_level_and_gives_traffic_recommendation(system):
    from multi_agent.scenarios import PRESETS
    r = system.run_cycle(T, PRESETS["no2_+45"])
    assert r["assessment"]["level"] >= 1
    assert any("road traffic" in x["action"] for x in r["assessment"]["recommendations"])


@need
def test_missing_data_gives_partial_assessment(system):
    r = system.run_cycle("2015-01-01 12:00")          # inside the long gap of the traffic data
    assert "ERROR" in [m["msg_type"] for m in r["messages"]] and r["assessment"]["level"] is None
