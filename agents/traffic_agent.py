"""
Agent 2 - Traffic Correlation Agent (Linear Regression)

Two linear regressions work together:

  (A) Traffic model  - trained on the Urban Traffic Density dataset.
      Traffic Density ~ city + vehicle type + weather + economy + weekday
                        + hour (sin/cos) + peak hour + random event
      It turns a traffic-restriction measure into an expected % change of
      traffic density (vehicle volume index).

  (B) Pollution model - trained on the India air-quality dataset.
      PM2.5 ~ NOx + city + month
      NOx (NO + NO2) is the classic tracer of road-traffic exhaust. The city
      and month terms absorb the background level (geography, season,
      crop burning, dust...), so the NOx coefficient measures how much PM2.5
      moves together with traffic emissions inside the same city and season.
      (CO was tested and dropped: one city, Ahmedabad, reports CO values
      about 10x higher than all others, which gave a negative coefficient.)

Why two models: the two Kaggle datasets were recorded in different places
(the traffic set describes simulated "futuristic" cities, the air set
describes Indian cities), so they cannot be joined row by row. A direct join
on hour/weekday gives a correlation of about 0.01. The agent therefore chains
(A) and (B) under one stated assumption: traffic-related emissions (NOx, NO2)
change in proportion to traffic density.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data_utils import MODEL_DIR

CAT = ["City", "Vehicle Type", "Weather", "Economic Condition", "Day Of Week"]
NUM = ["hour_sin", "hour_cos", "Is Peak Hour", "Random Event Occurred"]
TRACER = "NOx"
AIR_CAT = ["City", "month"]
# passenger cars in the traffic dataset; drones (deliveries/services) are exempt
PRIVATE = ["Car", "Autonomous Vehicle", "Flying Car"]

# Restriction measures, expressed as multipliers on the volume of each vehicle type
MEASURES = {
    "none": {"label": "No restriction", "private": 1.0, "others": 1.0, "peak_only": False},
    "peak_restriction": {"label": "Cars -50% at peak hours",
                         "private": 0.5, "others": 1.0, "peak_only": True},
    "odd_even": {"label": "Odd-even plate scheme (cars -50% all day)",
                 "private": 0.5, "others": 1.0, "peak_only": False},
    "private_ban": {"label": "Ban on non-essential car trips (cars -90%)",
                    "private": 0.1, "others": 1.0, "peak_only": False},
}


def _hour_feats(df):
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["Hour Of Day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["Hour Of Day"] / 24)
    return df


class TrafficAgent:
    name = "Traffic Correlation Agent (Linear Regression)"

    def __init__(self):
        self.traffic_model = None
        self.pollution_model = None
        self.fleet_share = None       # share of each vehicle type in the traffic data
        self.peak_prob = None         # P(peak hour | hour of day)
        self.metrics = {}

    # ---------- training ----------
    def fit(self, traffic: pd.DataFrame, air: pd.DataFrame, air_split: pd.Series):
        t = _hour_feats(traffic)
        rng = np.random.RandomState(0)
        idx = rng.rand(len(t)) < 0.8
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                                 ("num", "passthrough", NUM)])
        self.traffic_model = Pipeline([("prep", pre), ("lr", LinearRegression())])
        X, y = t[CAT + NUM], t["Traffic Density"]
        self.traffic_model.fit(X[idx], y[idx])
        p = self.traffic_model.predict(X[~idx])
        self.metrics["traffic_r2"] = float(r2_score(y[~idx], p))
        self.metrics["traffic_mae"] = float(mean_absolute_error(y[~idx], p))
        self.fleet_share = traffic["Vehicle Type"].value_counts(normalize=True).to_dict()
        self.peak_prob = traffic.groupby("Hour Of Day")["Is Peak Hour"].mean().to_dict()
        self.metrics["fleet_share"] = self.fleet_share

        a = air.dropna(subset=[TRACER, "PM2.5"]).copy()
        a["month"] = a["Date"].dt.month.astype(str)
        sp = air_split.loc[a.index]
        pre_a = ColumnTransformer([("num", "passthrough", [TRACER]),
                                   ("cat", OneHotEncoder(handle_unknown="ignore"), AIR_CAT)])
        self.pollution_model = Pipeline([("prep", pre_a), ("lr", LinearRegression())])
        self.pollution_model.fit(a.loc[sp == "train", [TRACER] + AIR_CAT],
                                 a.loc[sp == "train", "PM2.5"])
        for part in ["train", "test"]:
            m = sp == part
            pt = self.pollution_model.predict(a.loc[m, [TRACER] + AIR_CAT])
            self.metrics[f"pollution_r2_{part}"] = float(r2_score(a.loc[m, "PM2.5"], pt))
            self.metrics[f"pollution_mae_{part}"] = float(mean_absolute_error(a.loc[m, "PM2.5"], pt))
        seen = a["City"].isin(a.loc[sp == "train", "City"].unique())
        m = (sp == "test") & seen
        pt = self.pollution_model.predict(a.loc[m, [TRACER] + AIR_CAT])
        self.metrics["pollution_r2_test_seen_cities"] = float(r2_score(a.loc[m, "PM2.5"], pt))
        self.metrics["pollution_mae_test_seen_cities"] = float(mean_absolute_error(a.loc[m, "PM2.5"], pt))
        self.nox_coef = float(self.pollution_model.named_steps["lr"].coef_[0])
        self.metrics["nox_coef"] = self.nox_coef
        self.metrics["corr_with_pm25"] = {c: float(a[c].corr(a["PM2.5"])) for c in ["NO2", "NOx", "CO"]}
        # simple one-variable fit, reported for comparison
        simple = LinearRegression().fit(a.loc[sp == "train", [TRACER]], a.loc[sp == "train", "PM2.5"])
        self.metrics["simple_fit"] = {"coef": float(simple.coef_[0]),
                                      "intercept": float(simple.intercept_)}
        return self

    # ---------- (A) traffic ----------
    def predict_density(self, city="MetropolisX", vehicle="Car", weather="Clear",
                        economy="Stable", day="Monday", hour=8, peak=None, event=0) -> float:
        if peak is None:
            peak = round(self.peak_prob.get(hour, 0.0))
        row = pd.DataFrame([{"City": city, "Vehicle Type": vehicle, "Weather": weather,
                             "Economic Condition": economy, "Day Of Week": day,
                             "Hour Of Day": hour, "Is Peak Hour": int(peak),
                             "Random Event Occurred": int(event)}])
        return float(self.traffic_model.predict(_hour_feats(row)[CAT + NUM])[0])

    def daily_volume_index(self, measure="none", city="MetropolisX", weather="Clear",
                           economy="Stable", day="Monday") -> float:
        """Fleet-weighted traffic density summed over the 24 hours of a day."""
        m = MEASURES[measure]
        rows = []
        for h in range(24):
            for v, share in self.fleet_share.items():
                rows.append({"City": city, "Vehicle Type": v, "Weather": weather,
                             "Economic Condition": economy, "Day Of Week": day,
                             "Hour Of Day": h, "Is Peak Hour": self.peak_prob.get(h, 0.0),
                             "Random Event Occurred": 0, "share": share})
        df = pd.DataFrame(rows)
        dens = np.clip(self.traffic_model.predict(_hour_feats(df)[CAT + NUM]), 0, None)
        mult = np.where(df["Vehicle Type"].isin(PRIVATE), m["private"], m["others"])
        if m["peak_only"]:
            mult = np.where(df["Is Peak Hour"] > 0.5, mult, 1.0)
        return float((dens * df["share"] * mult).sum())

    def traffic_reduction(self, measure: str, **ctx) -> float:
        """Expected relative drop (0..1) of traffic volume for a measure."""
        base = self.daily_volume_index("none", **ctx)
        return 1.0 - self.daily_volume_index(measure, **ctx) / base

    # ---------- (B) pollution ----------
    def traffic_part_of_pm25(self, nox: float) -> float:
        """PM2.5 (ug/m3) that moves together with traffic NOx."""
        return float(max(self.nox_coef * nox, 0.0))

    def effect_of_reduction(self, pm25: float, no2: float, nox: float,
                            reduction: float) -> dict:
        """Expected PM2.5 / NO2 after cutting traffic by `reduction` (0..1)."""
        d_pm = min(reduction * self.traffic_part_of_pm25(nox), pm25)
        return {"traffic_reduction_%": round(100 * reduction, 1),
                "PM2.5_after": round(pm25 - d_pm, 1), "PM2.5_drop": round(d_pm, 1),
                "NO2_after": round(no2 * (1 - reduction), 1)}

    def analyse(self, pm25, no2, nox, ctx=None) -> dict:
        ctx = ctx or {}
        out = {"agent": self.name,
               "traffic_part_of_PM2.5": round(self.traffic_part_of_pm25(nox), 1),
               "measures": {}}
        for key, m in MEASURES.items():
            r = self.traffic_reduction(key, **ctx)
            out["measures"][key] = {"label": m["label"],
                                    **self.effect_of_reduction(pm25, no2, nox, r)}
        return out

    # ---------- persistence ----------
    def save(self, d=MODEL_DIR):
        joblib.dump(self, d / "traffic_agent.joblib")

    @staticmethod
    def load(d=MODEL_DIR):
        return joblib.load(d / "traffic_agent.joblib")
