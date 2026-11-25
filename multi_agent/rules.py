"""
multi_agent/rules.py - Collective decision logic of the coordinator
===================================================================
Part: decision and demonstration (HASSINE Imane)

The coordinator does NOT take a blind average. It applies explicit rules,
each one traceable (we know which agent triggered what):

R1 (precaution)   Final level = max(level observed over the last 24 h, level
                  forecast by the LSTM for the next 24 h, level given by the
                  logistic regression for the next 24 h).
R2 (confidence)   If the sources differ by 2 levels, low confidence; by 1 level,
                  medium; otherwise high. An agent in error -> partial.
R3 (traffic)      A traffic recommendation is only issued if the linear
                  regression shows a POSITIVE and SIGNIFICANT (p < 0.05) effect
                  of traffic on the pollutant responsible for the level.
R4 (anticipation) If the LSTM forecasts a peak at t+1 h, closer monitoring is
                  recommended even when the current level is low.

The recommendations are DECISION SUPPORT for the competent authorities; they
are never applied automatically.
"""
from __future__ import annotations

from typing import Any

import config

LABELS = config.RISK_LABELS


def pollutant_level(pollutant: str, value: float | None) -> int:
    """Level (0, 1, 2) caused by ONE pollutant, with the thresholds of config.py."""
    if value is None or value != value:
        return 0
    if pollutant == "pm25":
        return 2 if value > config.WHO_PM25_24H else int(value > config.AQI_PM25_BREAKPOINTS[1])
    return 2 if value > config.AQI_NO2_BREAKPOINTS[2] else int(value > config.AQI_NO2_BREAKPOINTS[1])


def responsible_pollutants(forecast: dict | None, risk: dict | None) -> list[str]:
    """Pollutants whose observed value (Agent 5) or forecast value (Agent 3) is,
    on its own, above the "Low" category."""
    out = []
    for p, obs_key, fc_key in (("no2", "no2_24hmax", "no2_next24max_pred"), ("pm25", "pm25_24h", "pm25_next24_pred")):
        vals = [(risk or {}).get(obs_key), (forecast or {}).get(fc_key)]
        if max(pollutant_level(p, v) for v in vals) >= 1:
            out.append(p)
    return out


def confidence(levels: list[int], partial: bool) -> str:
    if partial:
        return "partial"
    spread = max(levels) - min(levels)
    return {0: "high", 1: "medium"}.get(spread, "low")


def decide(forecast: dict[str, Any] | None, traffic: dict[str, Any] | None,
           risk: dict[str, Any] | None, errors: list[dict]) -> dict[str, Any]:
    sources: dict[str, int] = {}
    if risk:
        sources["observed, last 24 h (EPA/WHO thresholds)"] = risk["observed_level"]
        sources["logistic regression, next 24 h"] = risk["predicted_level"]
    if forecast:
        sources["LSTM forecast, next 24 h (EPA/WHO thresholds)"] = forecast["forecast_level"]
    if not sources:
        return {"level": None, "level_label": "Undetermined", "confidence": "none",
                "recommendations": [{"action": "Check that the agents are working",
                                     "reason": "No result available", "triggered_by": "errors"}],
                "sources": {}, "rules_applied": []}

    level = max(sources.values())                                   # R1
    rules = ["R1 precaution: maximum of the levels = " + LABELS[level]]
    conf = confidence(list(sources.values()), partial=bool(errors))  # R2
    rules.append(f"R2 confidence = {conf}")

    recos: list[dict[str, str]] = []
    if level == 0:
        recos.append({"action": "Normal monitoring of the measurement network",
                      "reason": "All sources indicate a low level",
                      "triggered_by": ", ".join(sources)})
    if level >= 1:
        recos.append({"action": "Increase monitoring of the I-35/I-94 near-road station",
                      "reason": f"{LABELS[level]} level detected", "triggered_by": ", ".join(
                          k for k, v in sources.items() if v >= 1)})
        recos.append({"action": "Inform sensitive groups (people with asthma, children, "
                                "elderly people) - general information, not medical advice",
                      "reason": "Concentrations above the EPA AQI 'Good' category",
                      "triggered_by": "EPA AQI thresholds"})
    if level == 2:
        recos.append({"action": "Publish an information alert for the population",
                      "reason": "WHO 24 h guideline for PM2.5 or 100 ppb of NO2 exceeded",
                      "triggered_by": ", ".join(k for k, v in sources.items() if v == 2)})

    # R3: traffic - only for the pollutant(s) RESPONSIBLE for the level
    culprits = responsible_pollutants(forecast, risk)
    if traffic and level >= 1:
        sig = [p for p in culprits if traffic.get(p, {}).get("significant_positive")]
        if sig:
            names = " and ".join("NO2" if p == "no2" else "PM2.5" for p in sig)
            eff = "; ".join(f"{'NO2' if p == 'no2' else 'PM2.5'}: +{traffic[p]['coef_per_1000']:.2f} "
                            f"{traffic[p]['unit']} per 1,000 veh./h" for p in sig)
            recos.append({"action": "Suggest that the authorities consider a temporary reduction "
                                    "of road traffic (traffic management, public transport)",
                          "reason": f"Positive and significant effect of traffic on {names} ({eff})",
                          "triggered_by": "Traffic Analysis Agent (linear regression)"})
            rules.append(f"R3 traffic: pollutant(s) responsible {culprits}, significant effect -> traffic recommendation issued")
        else:
            rules.append(f"R3 traffic: pollutant(s) responsible {culprits}, traffic effect not significant "
                         "-> no traffic recommendation")

    # R4: anticipation
    if forecast and forecast.get("peak_detected"):
        recos.append({"action": "Anticipate: possible peak forecast at t+1 h, keep active watch",
                      "reason": f"LSTM forecast: PM2.5 = {forecast['pm25_pred']:.1f} ug/m3, "
                                f"NO2 = {forecast['no2_pred']:.1f} ppb",
                      "triggered_by": "Pollution Prediction Agent (LSTM)"})
        rules.append("R4 anticipation: peak forecast")

    if errors:
        recos.append({"action": "Partial assessment: check the agents in error",
                      "reason": "; ".join(e["agent"] for e in errors), "triggered_by": "ERROR messages"})
    return {"level": level, "level_label": LABELS[level], "confidence": conf,
            "recommendations": recos, "sources": {k: LABELS[v] for k, v in sources.items()},
            "rules_applied": rules}
