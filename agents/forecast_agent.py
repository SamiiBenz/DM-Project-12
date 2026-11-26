"""
Agent 1 - Forecasting Agent (LSTM)

Role: read the last 14 days of pollutant measurements of a city and forecast
the daily mean PM2.5 and NO2 concentrations for the next 1, 2 and 3 days.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data_utils import (HORIZON, MODEL_DIR, POLLUTANTS, TARGETS, WINDOW,
                         add_calendar, pm25_band, split_of)

FEATURES = POLLUTANTS + ["doy_sin", "doy_cos"]


class LSTMNet(nn.Module):
    def __init__(self, n_features: int, n_outputs: int, hidden: int = 64, layers: int = 2,
                 target_idx=(0, 1)):
        super().__init__()
        self.target_idx = list(target_idx)
        self.horizon = n_outputs // len(self.target_idx)
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_outputs))

    def forward(self, x):
        out, _ = self.lstm(x)
        # residual design: the network predicts the CHANGE from the last observed day
        last = x[:, -1, self.target_idx].repeat(1, self.horizon)
        return last + self.head(out[:, -1, :])


class ForecastAgent:
    name = "Forecasting Agent (LSTM)"

    def __init__(self):
        self.model = None
        self.mu = None      # per-feature mean of log1p values (train set)
        self.sd = None

    # ---------- preprocessing ----------
    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[FEATURES].to_numpy(dtype=np.float32).copy()
        npol = len(POLLUTANTS)
        x[:, :npol] = np.log1p(np.clip(x[:, :npol], 0, None))
        return (x - self.mu) / self.sd

    def _target_idx(self):
        return [POLLUTANTS.index(t) for t in TARGETS]

    def make_windows(self, df: pd.DataFrame):
        """Sliding windows per city. Returns X, Y (scaled), meta (city, date t)."""
        X, Y, meta = [], [], []
        tid = self._target_idx()
        for city, g in df.groupby("City", sort=False):
            g = add_calendar(g.copy())
            z = self._transform(g)
            dates = g["Date"].to_numpy()
            ok = ~np.isnan(z).any(axis=1)
            for t in range(WINDOW - 1, len(g) - HORIZON):
                if not ok[t - WINDOW + 1:t + HORIZON + 1].all():
                    continue
                X.append(z[t - WINDOW + 1:t + 1])
                Y.append(z[t + 1:t + 1 + HORIZON][:, tid].reshape(-1))  # [d1_pm,d1_no2,d2_pm,...]
                meta.append((city, pd.Timestamp(dates[t])))
        meta = pd.DataFrame(meta, columns=["City", "Date"])
        return np.asarray(X, np.float32), np.asarray(Y, np.float32), meta

    # ---------- training ----------
    def fit(self, df: pd.DataFrame, epochs: int = 25, seed: int = 0, log=print):
        torch.manual_seed(seed)
        np.random.seed(seed)
        d = add_calendar(df.copy())
        train_rows = d[d["Date"].map(split_of) == "train"]
        raw = train_rows[FEATURES].to_numpy(dtype=np.float32).copy()
        npol = len(POLLUTANTS)
        raw[:, :npol] = np.log1p(np.clip(raw[:, :npol], 0, None))
        self.mu = np.nanmean(raw, axis=0).astype(np.float32)
        self.sd = (np.nanstd(raw, axis=0) + 1e-6).astype(np.float32)
        self.mu[npol:], self.sd[npol:] = 0.0, 1.0          # calendar features untouched

        X, Y, meta = self.make_windows(df)
        part = meta["Date"].map(split_of).to_numpy()
        Xtr, Ytr = torch.tensor(X[part == "train"]), torch.tensor(Y[part == "train"])
        Xva, Yva = torch.tensor(X[part == "val"]), torch.tensor(Y[part == "val"])
        log(f"windows: train={len(Xtr)} val={len(Xva)} test={(part == 'test').sum()}")

        self.model = LSTMNet(len(FEATURES), len(TARGETS) * HORIZON, target_idx=self._target_idx())
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
        lossf = nn.MSELoss()
        best, best_state, history = np.inf, None, []
        for ep in range(epochs):
            self.model.train()
            perm = torch.randperm(len(Xtr))
            tot = 0.0
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = lossf(self.model(Xtr[b]), Ytr[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sched.step()
            self.model.eval()
            with torch.no_grad():
                vl = lossf(self.model(Xva), Yva).item()
            history.append((tot / len(Xtr), vl))
            log(f"epoch {ep + 1:02d}  train_mse={tot / len(Xtr):.4f}  val_mse={vl:.4f}")
            if vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        return X, Y, meta, history

    # ---------- inference ----------
    def _inverse(self, yz: np.ndarray) -> np.ndarray:
        """scaled log targets -> concentrations (ug/m3)"""
        tid = self._target_idx()
        mu = np.tile(self.mu[tid], HORIZON)
        sd = np.tile(self.sd[tid], HORIZON)
        return np.expm1(yz * sd + mu)

    def predict_windows(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 2048):
                out.append(self.model(torch.tensor(X[i:i + 2048])).numpy())
        return self._inverse(np.vstack(out))

    def forecast(self, history: pd.DataFrame) -> dict:
        """history: >= 14 consecutive days with columns Date + POLLUTANTS.
        Returns the forecast for the 3 days after the last date."""
        h = history.sort_values("Date").tail(WINDOW).copy()
        if len(h) < WINDOW:
            raise ValueError(f"The forecasting agent needs {WINDOW} days of history, got {len(h)}.")
        h["Date"] = pd.to_datetime(h["Date"])
        h[POLLUTANTS] = h[POLLUTANTS].astype(float).interpolate(limit_direction="both")
        warnings = []
        for i, col in enumerate(POLLUTANTS):      # column with no value at all
            if h[col].isna().all():
                h[col] = float(np.expm1(self.mu[i]))  # typical value of the training set
                warnings.append(f"{col} missing in the whole window: replaced by its "
                                f"training-set typical value ({h[col].iloc[0]:.1f}).")
        h = add_calendar(h)
        z = self._transform(h)[None]
        y = self.predict_windows(z.astype(np.float32))[0]
        last = h["Date"].iloc[-1]
        days = []
        for k in range(HORIZON):
            pm, no2 = float(y[2 * k]), float(y[2 * k + 1])
            days.append({"date": (last + pd.Timedelta(days=k + 1)).date().isoformat(),
                         "PM2.5": round(pm, 1), "NO2": round(no2, 1),
                         "PM2.5_band": pm25_band(pm)})
        return {"agent": self.name, "last_observed": last.date().isoformat(), "forecast": days,
                "warnings": warnings}

    # ---------- persistence ----------
    def save(self, d=MODEL_DIR):
        torch.save(self.model.state_dict(), d / "lstm_forecaster.pt")
        json.dump({"mu": self.mu.tolist(), "sd": self.sd.tolist()},
                  open(d / "lstm_scaler.json", "w"))

    @classmethod
    def load(cls, d=MODEL_DIR):
        a = cls()
        s = json.load(open(d / "lstm_scaler.json"))
        a.mu, a.sd = np.array(s["mu"], np.float32), np.array(s["sd"], np.float32)
        a.model = LSTMNet(len(FEATURES), len(TARGETS) * HORIZON, target_idx=a._target_idx())
        a.model.load_state_dict(torch.load(d / "lstm_forecaster.pt", map_location="cpu"))
        a.model.eval()
        return a
