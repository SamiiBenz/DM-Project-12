"""
multi_agent/scenarios.py - SIMULATED scenarios
==============================================
Part: decision and demonstration (HASSINE Imane)

A scenario changes the last hours of a real HISTORICAL situation to see how
the system reacts. Results are always marked "SIMULATED": they are neither
measurements nor real forecasts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from logistic_regression.risk_classes import risk_class_array


@dataclass
class Scenario:
    name: str = "None (historical data)"
    traffic_factor: float = 1.0      # 1.3 = traffic +30 %
    pm25_add: float = 0.0            # ug/m3 added
    no2_add: float = 0.0             # ppb added
    hours: int = 6                   # number of hours changed (end of the window)

    @property
    def is_simulated(self) -> bool:
        return (self.traffic_factor != 1.0) or self.pm25_add != 0 or self.no2_add != 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_simulated"] = self.is_simulated
        return d


PRESETS = {
    "historical": Scenario(),
    "traffic_+30%": Scenario("Traffic increased by 30 %", traffic_factor=1.3),
    "traffic_-30%": Scenario("Traffic reduced by 30 %", traffic_factor=0.7),
    "pm25_+15": Scenario("PM2.5 raised by 15 ug/m3 for 24 h", pm25_add=15.0, hours=24),
    "no2_+45": Scenario("NO2 raised by 45 ppb for 6 h", no2_add=45.0),
    "severe_episode": Scenario("Severe pollution episode (traffic +30 %, PM2.5 +25, NO2 +40)",
                               traffic_factor=1.3, pm25_add=25.0, no2_add=40.0, hours=24),
}


def apply_scenario(df: pd.DataFrame, t: pd.Timestamp, sc: Scenario) -> pd.DataFrame:
    """Applies the scenario to the `hours` last hours up to t included, then
    recomputes the derived variables (traffic_k, rolling statistics, observed
    risk category). The real future values are not changed."""
    if not sc.is_simulated:
        return df
    out = df.copy()
    mask = (out.index > t - pd.Timedelta(hours=sc.hours)) & (out.index <= t)
    out.loc[mask, "traffic_volume"] *= sc.traffic_factor
    out.loc[mask, "pm25"] += sc.pm25_add
    out.loc[mask, "no2"] += sc.no2_add
    out["traffic_k"] = out["traffic_volume"] / 1000.0
    out["pm25_24h"] = out["pm25"].rolling(24, min_periods=18).mean()
    out["no2_24hmax"] = out["no2"].rolling(24, min_periods=18).max()
    out["no2_3h"] = out["no2"].rolling(3, min_periods=2).mean()
    out["risk"] = risk_class_array(out["pm25_24h"], out["no2_24hmax"])
    return out
