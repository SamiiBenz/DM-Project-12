"""
agents.py - Multi-agent architecture of Project 12
===================================================
  DataAgent        (BENZETTA Sami) ingests + cleans data, serves history windows
  TrafficAgent     (BENZETTA Sami) linear regression: PM2.5 vs traffic volume, what-if on traffic cuts
  ForecastAgent    (BOUCHATAL Zakaria) LSTM: PM2.5 and NO2 forecast for tomorrow
  AlertAgent       (HASSINE Imane) logistic regression: probability of a pollution peak -> health alert
  CoordinatorAgent (HASSINE Imane) combines the messages and decides the restriction level
Agents communicate through explicit messages (dicts) that are logged, so the demo can show
who said what. `AirQualitySystem` is the orchestrator used by the notebook and the web app.
"""
import json, os
import numpy as np
import pandas as pd
from .data import (load_clean, make_windows, chronological_split, Scaler, FEATURES, TARGETS, IDX,
                   WINDOW, ALERT_THRESHOLD, SENSITIVE_LEVEL, SEVERE_LEVEL, ROOT)
from .models import (LSTM, LinearRegressionRidge, LogisticRegression, mae, rmse, r2,
                     classification_report, best_threshold)

MODEL_DIR = os.path.join(ROOT, "models")
LAST_IDX = [FEATURES.index(t) for t in TARGETS]   # positions of PM2.5 / NO2 inside the feature vector

ALERT_LEVELS = [
    (0, "GREEN - Normal", "No restriction. Routine monitoring."),
    (1, "YELLOW - Health advisory", "Public health advisory: sensitive groups limit outdoor activity; encourage public transport."),
    (2, "ORANGE - Traffic restrictions", "Vehicle restrictions (e.g. odd-even scheme, heavy-truck ban in daytime), dust control on construction sites."),
    (3, "RED - Emergency", "Emergency plan: strict vehicle restriction, school closures/online classes, work-from-home advice, industrial curbs."),
]
TRAFFIC_CUT = {0: 0.0, 1: 0.05, 2: 0.25, 3: 0.40}    # assumed share of traffic removed by each level
TRAFFIC_SHARE = 0.20   # ASSUMPTION (adjustable): share of PM2.5 attributable to road traffic, used only when the data show no usable traffic effect


class Message(dict):
    """A message exchanged between two agents."""
    def __init__(self, sender, to, kind, **content): super().__init__(sender=sender, to=to, kind=kind, **content)


# ------------------------------------------------------------------ Agent A
class DataAgent:
    name = "DataAgent"
    def __init__(self):
        self.df = load_clean()
        self.cities = sorted(self.df["City"].unique())
    def window(self, city, date):
        """Return the last WINDOW days ending at `date` (feature matrix) + the dataframe slice."""
        g = self.df[self.df["City"] == city].reset_index(drop=True)
        idx = g.index[g["Date"] == pd.Timestamp(date)]
        if len(idx) == 0 or idx[0] < WINDOW - 1: raise ValueError("date not available for this city")
        i = idx[0]; w = g.iloc[i - WINDOW + 1:i + 1]
        if (w["Date"].iloc[-1] - w["Date"].iloc[0]).days != WINDOW - 1: raise ValueError("not enough consecutive days of data before this date")
        nxt = g.iloc[i + 1] if i + 1 < len(g) else None
        return w, nxt, g.iloc[max(0, i - 29):i + 1]


# ------------------------------------------------------------------ Agent A2
class TrafficAgent:
    name = "TrafficAgent"
    def fit(self, df, train_mask_dates):
        """PM2.5(t) = b0 + b1*Traffic + seasonal terms + city dummies  (controls for confounders)."""
        d = df[df["Date"] < train_mask_dates].copy(); self.cities = sorted(df["City"].unique())
        X = self._design(d); self.model = LinearRegressionRidge().fit(X, d["PM2.5"].values)
        self.beta = float(self.model.w[1]); self.beta_se = float(self.model.se[1])
        self.t_stat = self.beta / self.beta_se; self.data_driven = bool(self.beta > 0 and self.t_stat > 2)
        pred = self.model.predict(X); self.r2_train = r2(d["PM2.5"].values, pred)
        self.corr = float(np.corrcoef(d["Traffic_Index"], d["PM2.5"])[0, 1])
        # city-wise simple correlations (for the report)
        self.corr_city = {c: float(np.corrcoef(g["Traffic_Index"], g["PM2.5"])[0, 1]) for c, g in d.groupby("City")}
        return self
    def _design(self, d):
        cols = [d["Traffic_Index"].values, d["Temperature"].values, d["Humidity"].values, d["Wind"].values, d["sin_doy"].values, d["cos_doy"].values]
        cols += [(d["City"] == c).astype(float).values for c in self.cities[1:]]
        return np.column_stack(cols)
    def evaluate(self, d):
        p = self.model.predict(self._design(d)); y = d["PM2.5"].values
        return dict(mae=mae(y, p), rmse=rmse(y, p), r2=r2(y, p))
    def estimate_reduction(self, traffic_now, cut, pm25=None):
        """Expected PM2.5 change (AQI points, negative = improvement) if traffic is reduced by the fraction `cut`.
        If the regression finds a significant positive traffic effect it is used; otherwise (no usable signal in the data)
        we fall back on the explicit ASSUMPTION that road traffic causes TRAFFIC_SHARE of PM2.5."""
        if self.data_driven or pm25 is None: return float(-self.beta * traffic_now * cut)
        return float(-TRAFFIC_SHARE * pm25 * cut)
    def handle(self, msg):
        if self.data_driven:
            txt = f"Regression: a typical-day increase of traffic (+1.0 index) is associated with {self.beta:+.1f} PM2.5 AQI points (t={self.t_stat:.1f}); using it for what-if estimates."
        else:
            txt = (f"Regression finds NO significant traffic effect (coefficient {self.beta:+.1f}, t={self.t_stat:.1f}); "
                   f"what-if estimates use the assumption that traffic causes {TRAFFIC_SHARE:.0%} of PM2.5.")
        return Message(self.name, "CoordinatorAgent", "traffic_effect", beta=self.beta, beta_se=self.beta_se, data_driven=self.data_driven, text=txt)


# ------------------------------------------------------------------ Agent B
class ForecastAgent:
    name = "ForecastAgent"
    def fit(self, X, Y, masks, hidden=32, epochs=60, verbose=True):
        tr, va, te = masks
        D = Y - X[:, -1, LAST_IDX]                       # target = change w.r.t. the last observed value
        self.xs = Scaler().fit(X[tr].reshape(-1, X.shape[2])); self.ys = Scaler().fit(D[tr])
        f = lambda A: self.xs.transform(A.reshape(-1, A.shape[2])).reshape(A.shape)
        self.net = LSTM(X.shape[2], hidden, Y.shape[1], seed=0)
        self.net.fit(f(X[tr]), self.ys.transform(D[tr]), f(X[va]), self.ys.transform(D[va]), epochs=epochs, verbose=verbose)
        return self
    def predict(self, X):
        f = self.xs.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)
        return np.maximum(self.ys.inverse(self.net.predict(f)) + X[:, -1, LAST_IDX], 1.0)
    def save(self):
        os.makedirs(MODEL_DIR, exist_ok=True); self.net.save(os.path.join(MODEL_DIR, "lstm.npz"))
        np.savez(os.path.join(MODEL_DIR, "lstm_scalers.npz"), xmu=self.xs.mu, xsd=self.xs.sd, ymu=self.ys.mu, ysd=self.ys.sd)
    def load(self):
        self.net = LSTM(len(FEATURES), 32, len(TARGETS)).load(os.path.join(MODEL_DIR, "lstm.npz"))
        d = np.load(os.path.join(MODEL_DIR, "lstm_scalers.npz")); self.xs = Scaler(); self.ys = Scaler()
        self.xs.mu, self.xs.sd, self.ys.mu, self.ys.sd = d["xmu"], d["xsd"], d["ymu"], d["ysd"]; return self
    def handle(self, window_features):
        p = self.predict(window_features[None])[0]
        return Message(self.name, "AlertAgent", "forecast", pm25=float(p[0]), no2=float(p[1]),
                       text=f"LSTM forecast for tomorrow: PM2.5 = {p[0]:.0f} AQI points, NO2 = {p[1]:.1f}.")


# ------------------------------------------------------------------ Agent C
class AlertAgent:
    name = "AlertAgent"
    COLS = ["pm25_fc", "no2_fc", "pm25_now", "traffic", "temperature", "humidity", "wind", "sin_doy", "cos_doy"]
    def fit(self, feats_tr, y_tr, feats_va, y_va):
        self.sc = Scaler().fit(feats_tr); self.model = LogisticRegression(l2=1.0).fit(self.sc.transform(feats_tr), y_tr)
        self.threshold = best_threshold(y_va, self.model.predict_proba(self.sc.transform(feats_va)), beta=1.0)
        return self
    def proba(self, feats): return self.model.predict_proba(self.sc.transform(np.atleast_2d(feats)))
    def handle(self, fc_msg, pm25_now, traffic, temp, hum, wind, sin_doy, cos_doy):
        p = float(self.proba([fc_msg["pm25"], fc_msg["no2"], pm25_now, traffic, temp, hum, wind, sin_doy, cos_doy])[0])
        return Message(self.name, "CoordinatorAgent", "alert", prob=p, alert=bool(p >= self.threshold),
                       text=f"Probability that tomorrow's PM2.5 reaches {ALERT_THRESHOLD:.0f} AQI points: {p:.0%} (alert threshold {self.threshold:.0%}).")


class CoordinatorAgent:
    """Chooses the lightest restriction level that is expected to bring PM2.5 back under the threshold."""
    name = "CoordinatorAgent"
    def decide(self, fc, al, tr_msg, traffic_now, traffic_agent):
        pm = fc["pm25"]; prob = al["prob"]
        if not al["alert"]:
            level = 0
        else:
            level = 1
            for lv in (1, 2, 3):
                level = lv
                if pm + traffic_agent.estimate_reduction(traffic_now, TRAFFIC_CUT[lv], pm) < ALERT_THRESHOLD: break
            if pm + traffic_agent.estimate_reduction(traffic_now, TRAFFIC_CUT[level], pm) >= ALERT_THRESHOLD:
                level = 3 if pm >= SENSITIVE_LEVEL else 2          # traffic cuts alone cannot fix it: escalate proportionally to severity
        if prob >= 0.90 and pm >= SEVERE_LEVEL: level = max(level, 3)   # severe episode: never go lighter than RED
        cut = TRAFFIC_CUT[level]; drop = traffic_agent.estimate_reduction(traffic_now, cut, pm)
        after = pm + drop
        return dict(level=level, label=ALERT_LEVELS[level][1], measures=ALERT_LEVELS[level][2],
                    traffic_cut_pct=cut * 100, pm25_expected_drop=-drop, pm25_after=after,
                    sufficient=bool(after < ALERT_THRESHOLD or level == 0))


# ------------------------------------------------------------------ orchestrator
class AirQualitySystem:
    def __init__(self, retrain=False, verbose=True):
        self.data = DataAgent(); df = self.data.df
        X, Y, meta = make_windows(df); self.meta = meta
        self.masks = chronological_split(meta); tr, va, te = self.masks
        self.X, self.Y = X, Y
        self.cutoff = meta["Date"][te].min()           # first test date
        self.val_start = meta["Date"][va].min()
        self.traffic = TrafficAgent().fit(df, self.val_start)
        self.forecast = ForecastAgent()
        if not retrain and os.path.exists(os.path.join(MODEL_DIR, "lstm.npz")):
            self.forecast.load()
        else:
            self.forecast.fit(X, Y, self.masks, verbose=verbose); self.forecast.save()
        # logistic regression is trained on LSTM forecasts of the training+validation periods
        P = self.forecast.predict(X); self.P = P
        F, y = self._alert_features(X, P, Y, meta)
        self.alert = AlertAgent().fit(F[tr], y[tr], F[va], y[va]); self.coord = CoordinatorAgent()
        self.F, self.y = F, y
        self.metrics = self._evaluate()

    @staticmethod
    def _alert_features(X, P, Y, meta):
        last = X[:, -1, :]
        F = np.column_stack([P[:, 0], P[:, 1], last[:, IDX["PM2.5"]], last[:, IDX["Traffic_Index"]], last[:, IDX["Temperature"]], last[:, IDX["Humidity"]],
                             last[:, IDX["Wind"]], last[:, IDX["sin_doy"]], last[:, IDX["cos_doy"]]])
        return F, (Y[:, 0] >= ALERT_THRESHOLD).astype(float)

    def _evaluate(self):
        tr, va, te = self.masks; Y, P = self.Y, self.P; out = {}
        persist = self.X[:, -1, LAST_IDX]
        for name, m in (("validation", va), ("test", te)):
            out[name] = {
                "pm25": dict(mae=mae(Y[m, 0], P[m, 0]), rmse=rmse(Y[m, 0], P[m, 0]), r2=r2(Y[m, 0], P[m, 0])),
                "no2": dict(mae=mae(Y[m, 1], P[m, 1]), rmse=rmse(Y[m, 1], P[m, 1]), r2=r2(Y[m, 1], P[m, 1])),
                "persistence_pm25": dict(mae=mae(Y[m, 0], persist[m, 0]), rmse=rmse(Y[m, 0], persist[m, 0]), r2=r2(Y[m, 0], persist[m, 0])),
                "persistence_no2": dict(mae=mae(Y[m, 1], persist[m, 1]), rmse=rmse(Y[m, 1], persist[m, 1]), r2=r2(Y[m, 1], persist[m, 1])),
            }
        prob = self.alert.proba(self.F[te]); out["alert_test"] = classification_report(self.y[te], prob, self.alert.threshold)
        out["alert_test_at_0.5"] = classification_report(self.y[te], prob, 0.5)
        pp = persist[te, 0] >= ALERT_THRESHOLD   # naive baseline: "tomorrow = today"
        out["alert_baseline_persistence"] = classification_report(self.y[te], pp.astype(float), 0.5)
        d = self.df_test()
        out["traffic"] = dict(beta=self.traffic.beta, beta_se=self.traffic.beta_se, t_stat=self.traffic.t_stat, data_driven=self.traffic.data_driven, corr=self.traffic.corr,
                              corr_city=self.traffic.corr_city, r2_train=self.traffic.r2_train, test=self.traffic.evaluate(d))
        out["alert_threshold"] = ALERT_THRESHOLD; out["alert_prob_threshold"] = self.alert.threshold
        out["n_samples"] = dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()))
        out["lstm_history"] = self.forecast.net.history if hasattr(self.forecast.net, "history") else None
        return out

    def df_test(self):
        df = self.data.df; return df[df["Date"] >= self.cutoff]

    # ---------------------------- the main entry point (used by the web interface)
    def run(self, city, date, overrides=None):
        """Run the whole agent pipeline for `city` on `date` (decision for the next day).
        overrides: optional dict(pm25=, no2=, traffic=) replacing the values observed on the last day."""
        w, nxt, hist = self.data.window(city, date)
        feats = w[FEATURES].values.copy(); overrides = {k: v for k, v in (overrides or {}).items() if v not in (None, "")}
        for key, col in (("pm25", IDX["PM2.5"]), ("no2", IDX["NO2"]), ("traffic", IDX["Traffic_Index"])):
            if key in overrides: feats[-1, col] = float(overrides[key])
        log = []
        m1 = self.traffic.handle(None); log.append(m1)
        m2 = self.forecast.handle(feats); log.append(m2)
        iP, iT, iS, iC = IDX["PM2.5"], IDX["Traffic_Index"], IDX["sin_doy"], IDX["cos_doy"]
        m3 = self.alert.handle(m2, feats[-1, iP], feats[-1, iT], feats[-1, IDX["Temperature"]], feats[-1, IDX["Humidity"]], feats[-1, IDX["Wind"]], feats[-1, iS], feats[-1, iC]); log.append(m3)
        d = self.coord.decide(m2, m3, m1, float(feats[-1, iT]), self.traffic)
        log.append(Message("CoordinatorAgent", "User", "decision", text=f"{d['label']} - {d['measures']}", **d))
        return dict(city=city, date=str(pd.Timestamp(date).date()), forecast=dict(pm25=m2["pm25"], no2=m2["no2"]),
                    alert=dict(prob=m3["prob"], triggered=m3["alert"], threshold=self.alert.threshold),
                    decision=d, today=dict(pm25=float(feats[-1, iP]), no2=float(feats[-1, IDX["NO2"]]), traffic=float(feats[-1, iT])),
                    actual_next=(None if nxt is None else dict(pm25=float(nxt["PM2.5"]), no2=float(nxt["NO2"]))),
                    history=dict(dates=[str(x.date()) for x in hist["Date"]], pm25=[float(x) for x in hist["PM2.5"]],
                                 no2=[float(x) for x in hist["NO2"]], traffic=[float(x) for x in hist["Traffic_Index"]]),
                    messages=[{k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in m.items()} for m in log],
                    threshold=ALERT_THRESHOLD)

    def available_dates(self, city):
        """Dates (test period) for which a window of 14 consecutive days exists. The forecast is for the next day."""
        m = self.meta[self.masks[2] & (self.meta["City"] == city).values]
        return [str(pd.Timestamp(d).date()) for d in sorted(m["Date"].values)]
