"""
main.py - Single entry point of the project
===========================================
    python main.py download          # download the official data
    python main.py eda               # exploratory analysis
    python main.py train-lstm        # LSTM (Minneapolis + Delhi)
    python main.py train-linear      # linear regression traffic / pollution
    python main.py train-logistic    # logistic regression (after train-lstm)
    python main.py train             # the three, in this order
    python main.py demo              # demonstration of the multi-agent system (terminal)
    python main.py run --time "2018-01-05 02:00" --scenario historical
    streamlit run dashboard/app.py   # interactive demonstration

SIMULATED scenarios: historical, traffic_+30%, traffic_-30%, pm25_+15, no2_+45, severe_episode
"""
from __future__ import annotations

import argparse
import json
import logging

import config

DEMO_PLAN = [
    # (historical hour of the 2018 test period, scenario)
    ("2018-03-06 08:00", "historical"), ("2018-03-06 08:00", "traffic_+30%"),
    ("2018-03-06 08:00", "traffic_-30%"), ("2018-03-06 08:00", "pm25_+15"),
    ("2018-03-06 08:00", "no2_+45"), ("2018-03-06 08:00", "severe_episode"),
    ("2018-05-15 03:00", "historical"), ("2018-05-15 03:00", "severe_episode"),
    ("2018-01-05 02:00", "historical"), ("2018-01-05 02:00", "traffic_-30%"),
]


def print_run(run: dict) -> None:
    a = run["assessment"]
    sim = " [SIMULATED SCENARIO]" if run["scenario"]["is_simulated"] else ""
    print(f"\n=== Cycle {run['correlation_id']} - historical data of {run['data_time']}{sim} ===")
    print("Messages:", " -> ".join(f"{m['msg_type']}({m['sender']})" for m in run["messages"]))
    fc, rk, tr = (a["inputs"].get(k, {}) for k in ("FORECAST", "RISK_ASSESSMENT", "TRAFFIC_IMPACT"))
    if fc:
        print(f"LSTM               : next hour PM2.5 = {fc['pm25_pred']:.1f} ug/m3, NO2 = {fc['no2_pred']:.1f} ppb"
              f" | next 24 h: mean PM2.5 = {fc['pm25_next24_pred']:.1f}, max NO2 = {fc['no2_next24max_pred']:.1f}"
              f" | peak: {fc['peak_detected']}")
    if tr:
        n = tr["no2"]
        print(f"Linear regression  : +{n['coef_per_1000']:.2f} ppb NO2 per 1,000 veh./h (p = {n['p_value']:.1e})"
              f" | scenario change = {n['scenario_delta']:+.2f} ppb")
    if rk:
        p = rk["probabilities"]
        print(f"Logistic (next 24h): Low {p['Low']:.0%} | Moderate {p['Moderate']:.0%} | High {p['High']:.0%}"
              f" | alert: {rk['alert']}")
    print(f"Coordination       : level {a['level_label']} (confidence {a['confidence']})")
    for r in a["recommendations"]:
        print(f"  - {r['action']}   [{r['triggered_by']}]")


def cmd_demo() -> None:
    from multi_agent.scenarios import PRESETS
    from multi_agent.system import MultiAgentSystem
    system, summary = MultiAgentSystem(), []
    for t, key in DEMO_PLAN:
        run = system.run_cycle(t, PRESETS[key])
        print_run(run)
        a = run["assessment"]
        fc, rk, tr = (a["inputs"].get(k, {}) for k in ("FORECAST", "RISK_ASSESSMENT", "TRAFFIC_IMPACT"))
        summary.append({"time": t, "scenario": key, "simulated": PRESETS[key].is_simulated,
                        "level": a["level_label"], "confidence": a["confidence"],
                        "pm25_pred": fc.get("pm25_pred"), "no2_pred": fc.get("no2_pred"),
                        "pm25_next24_pred": fc.get("pm25_next24_pred"), "no2_next24max_pred": fc.get("no2_next24max_pred"),
                        "p_high": rk.get("probabilities", {}).get("High"), "alert": rk.get("alert"),
                        "actual_next24_class": fc.get("actual", {}).get("risk_next24"),
                        "no2_traffic_delta": tr.get("no2", {}).get("scenario_delta"),
                        "recommendations": [r["action"] for r in a["recommendations"]],
                        "n_messages": len(run["messages"])})
    config.DEMO_FILE.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary saved:", config.DEMO_FILE)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Project 12 - Multi-agent environmental surveillance")
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("download", "eda", "train-lstm", "train-linear", "train-logistic", "train", "demo"):
        sub.add_parser(c)
    r = sub.add_parser("run")
    r.add_argument("--time", default="2018-01-05 02:00")
    r.add_argument("--scenario", default="historical")
    a = p.parse_args()
    if a.cmd == "download":
        import sys
        from common.download_data import main as download
        sys.argv = sys.argv[:1]
        download()
    elif a.cmd == "eda":
        from common.eda import main as eda
        eda()
    elif a.cmd in ("train-lstm", "train"):
        from lstm.train_lstm import main as train_lstm
        train_lstm()
    if a.cmd in ("train-linear", "train"):
        from linear_regression.train_linear import main as train_linear
        train_linear()
    if a.cmd in ("train-logistic", "train"):
        from logistic_regression.train_logistic import main as train_logistic
        train_logistic()
    if a.cmd == "demo":
        cmd_demo()
    elif a.cmd == "run":
        from multi_agent.scenarios import PRESETS
        from multi_agent.system import MultiAgentSystem
        print_run(MultiAgentSystem().run_cycle(a.time, PRESETS[a.scenario]))


if __name__ == "__main__":
    main()
