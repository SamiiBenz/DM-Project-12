"""
multi_agent/agents/data_processing_agent.py - Agent 2: processing and preparation
=================================================================================
Part: data collection and preparation (BENZETTA Sami)

Listens to: DATA_READY     Sends: FEATURES_READY
- builds the unified hourly dataset (cleaning, alignment, features);
- applies a SIMULATED scenario if one is chosen;
- extracts, for the hour t analysed, the complete 24-hour window (LSTM
  input) and the current observation row.
"""
from __future__ import annotations

import joblib
import pandas as pd

import config
from common.dataset import build_dataset
from multi_agent.base_agent import BaseAgent
from multi_agent.communication import Message, MessageType
from multi_agent.scenarios import Scenario, apply_scenario


class DataProcessingAgent(BaseAgent):
    subscriptions = (MessageType.DATA_READY,)
    description = "Cleans, aligns, builds the features and the time windows of the LSTM."

    def __init__(self, bus) -> None:
        super().__init__("DataProcessingAgent", bus)
        self._df: pd.DataFrame | None = None
        self._meta = None

    def dataset(self, raw) -> pd.DataFrame:
        if self._df is None:
            self._df = build_dataset(*raw)
        return self._df

    def handle(self, message: Message) -> None:
        df = self.dataset(message.payload["raw"])
        if self._meta is None:
            self._meta = joblib.load(config.LSTM_META_FILE)
        t = pd.Timestamp(message.data_time)
        sc: Scenario = message.payload.get("scenario") or Scenario()
        d = apply_scenario(df, t, sc)

        W = self._meta["window"]
        win = d.loc[:t].tail(W)
        feats = self._meta["features"]
        complete = len(win) == W and not win[feats].isna().any().any() and win.index[-1] == t
        if not complete:
            raise ValueError(f"Incomplete window at {t} (missing data): choose another hour")
        current = d.loc[t].to_dict()
        nxt = t + pd.Timedelta(hours=1)
        actual = {"pm25_next_hour": df["pm25"].get(nxt), "no2_next_hour": df["no2"].get(nxt),
                  "pm25_next24_mean": df["pm25_fwd24"].get(nxt), "no2_next24_max": df["no2_fwd24max"].get(nxt),
                  "risk_next24": df["risk_next24"].get(t)}
        quality = {"window_start": str(win.index[0]), "window_end": str(t),
                   "missing_in_window": int(win[feats].isna().sum().sum())}
        self.last_output = {"t": str(t), "scenario": sc.to_dict(), **quality,
                            "pm25": current["pm25"], "no2": current["no2"],
                            "traffic_volume": current["traffic_volume"]}
        self.send(MessageType.FEATURES_READY,
                  {"window_df": win, "current": current, "scenario": sc,
                   "actual": actual, "quality": quality},
                  message.correlation_id, message.data_time)
