"""
multi_agent/agents/data_collection_agent.py - Agent 1: data collection and checks
=================================================================================
Part: data collection and preparation (BENZETTA Sami)

Listens to: START          Sends: DATA_READY
(uses common/loading.py)
- loads the 3 raw files (EPA PM2.5, EPA NO2, UCI traffic);
- checks the schema (expected columns), the units and the coverage;
- counts the missing values;
- keeps the data in memory (loaded only once per session).
"""
from __future__ import annotations

import config
from common.loading import epa_site_summary, load_epa, load_traffic
from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType


class DataCollectionAgent(BaseAgent):
    subscriptions = (MessageType.START,)
    description = "Loads the EPA and UCI datasets, checks formats, units and missing values."

    def __init__(self, bus) -> None:
        super().__init__("DataCollectionAgent", bus)
        self._cache = None

    def load(self):
        if self._cache is None:
            pm, no2 = load_epa(config.EPA_PM25_FILE), load_epa(config.EPA_NO2_FILE)
            tr = load_traffic(config.TRAFFIC_FILE)
            self._cache = (pm, no2, tr)
        return self._cache

    def handle(self, message: Message) -> None:
        pm, no2, tr = self.load()
        report = {
            "pm25_rows": len(pm), "no2_rows": len(no2), "traffic_rows": len(tr),
            "pm25_units": sorted(pm["Units of Measure"].unique().tolist()),
            "no2_units": sorted(no2["Units of Measure"].unique().tolist()),
            "pm25_sites": int(pm["site_id"].nunique()), "no2_sites": int(no2["site_id"].nunique()),
            "traffic_duplicated_hours": int(tr["datetime"].duplicated().sum()),
            "traffic_period": [str(tr["datetime"].min()), str(tr["datetime"].max())],
            "no2_site_summary": epa_site_summary(no2).head(3).astype(str).to_dict("records"),
        }
        self.last_output = report
        self.send(MessageType.DATA_READY, {"raw": (pm, no2, tr), "report": report,
                                           **message.payload}, message.correlation_id,
                  message.data_time)
