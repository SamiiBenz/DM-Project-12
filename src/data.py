"""
data.py - Data layer (BENZETTA Sami)
================================
Dataset: DEAP - "Deciphering Environmental Air Pollution with Large Scale City Data" (Bhattacharyya, Nag, Ghosh, IJCAI 2022).
Free, MIT licence: https://github.com/mayukh18/DEAP  ->  data/deap-us-cities/city_pollution_data.csv
Daily records for 54 US cities (2019-01-01 .. 2020-12-11):
  - air pollutants (PM2.5, NO2, ...) and weather from the Air Quality Open Data Platform (aqicn.org, US-EPA normalised;
    PM2.5 is expressed in US AQI points)
  - traffic: daily total vehicle travel ("million miles") of the city's county (US Bureau of Transportation Statistics)
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT, "data", "deap-us-cities", "city_pollution_data.csv")

# UNITS: the PM2.5 values of this dataset are whole numbers with a maximum of 507, i.e. US AQI index points (aqicn publishes
# pollutants converted to the US EPA scale), NOT ug/m3. The dataset documentation does not say so explicitly: this is our reading.
ALERT_THRESHOLD = 51.0   # PM2.5 AQI points: lower bound of the US EPA band "Moderate" (above 50 = no longer "Good") -> a pollution peak
SENSITIVE_LEVEL = 101.0  # lower bound of "Unhealthy for Sensitive Groups"
SEVERE_LEVEL = 151.0     # lower bound of "Unhealthy"
WINDOW = 14              # days of history given to the LSTM
MIN_DAYS = 600           # keep cities having at least this many days with PM2.5, NO2 and traffic
FEATURES = ["PM2.5", "NO2", "Traffic_Index", "Temperature", "Humidity", "Wind", "sin_doy", "cos_doy"]
IDX = {n: i for i, n in enumerate(FEATURES)}
TARGETS = ["PM2.5", "NO2"]   # forecast at t+1

RENAME = {"pm25_median": "PM2.5", "no2_median": "NO2", "temperature_median": "Temperature",
          "humidity_median": "Humidity", "wind-speed_median": "Wind", "mil_miles": "Traffic_miles"}
PHYS_RANGE = {"Temperature": (-40, 50), "Humidity": (0, 100), "Wind": (0, 25), "NO2": (0, 80), "PM2.5": (0, 500)}   # physically plausible values


def load_raw():
    d = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    return d


def select_cities(d, min_days=MIN_DAYS):
    ok = d.dropna(subset=["pm25_median", "no2_median", "mil_miles"]).groupby("City").size()
    return sorted(ok[ok >= min_days].index)


def clean(d, cities=None):
    """Select cities, remove impossible values, fill short gaps, add features.
    Traffic_Index = daily county vehicle-miles divided by the city's median -> 1.0 is a typical day (comparable between cities)."""
    cities = cities or select_cities(d)
    d = d[d["City"].isin(cities)].rename(columns=RENAME)
    keep = ["City", "State", "Date", "PM2.5", "NO2", "Traffic_miles", "Temperature", "Humidity", "Wind"]
    d = d[keep].sort_values(["City", "Date"])
    out = []
    for city, g in d.groupby("City"):
        g = g.set_index("Date").asfreq("D"); g["City"] = city; g["State"] = g["State"].ffill().bfill()
        for c, (lo, hi) in PHYS_RANGE.items(): g.loc[(g[c] < lo) | (g[c] > hi), c] = np.nan      # impossible values -> missing
        num = ["PM2.5", "NO2", "Traffic_miles", "Temperature", "Humidity", "Wind"]
        g[num] = g[num].interpolate(limit=7, limit_area="inside")                                 # gaps of at most 7 days
        g["Traffic_Index"] = g["Traffic_miles"] / g["Traffic_miles"].median()
        out.append(g.dropna(subset=num).reset_index())
    df = pd.concat(out, ignore_index=True)
    doy = df["Date"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25); df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    df["Weekday"] = df["Date"].dt.dayofweek
    return df


def load_clean():
    return clean(load_raw())


class Scaler:
    """Standardisation (mean 0, std 1) fitted on the training period only."""
    def fit(self, X): self.mu = X.mean(0); self.sd = X.std(0) + 1e-8; return self
    def transform(self, X): return (X - self.mu) / self.sd
    def inverse(self, X): return X * self.sd + self.mu


def make_windows(df, window=WINDOW, features=FEATURES, targets=TARGETS):
    """Supervised samples: the last `window` CONSECUTIVE days -> values at t+1 (windows crossing a data gap are skipped).
    Meta = (city, date of the LAST day of the window)."""
    X, Y, meta = [], [], []
    for city, g in df.groupby("City"):
        F = g[features].values; T = g[targets].values; D = g["Date"].values
        for i in range(window, len(g)):
            if (D[i] - D[i - window]) != np.timedelta64(window, "D"): continue
            X.append(F[i - window:i]); Y.append(T[i]); meta.append((city, D[i - 1]))
    return np.array(X), np.array(Y), pd.DataFrame(meta, columns=["City", "Date"])


def chronological_split(meta, train=0.6, val=0.2):
    """Split by date (no shuffling: avoids look-ahead leakage). Returns boolean masks (train, val, test)."""
    d = meta["Date"].values; ds = np.sort(np.unique(d))
    t1 = ds[int(len(ds) * train)]; t2 = ds[int(len(ds) * (train + val))]
    return d < t1, (d >= t1) & (d < t2), d >= t2
