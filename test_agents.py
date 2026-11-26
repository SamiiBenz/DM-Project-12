"""
Automatic tests of the multi-agent system (run after train.py).

    python test_agents.py
"""
import pandas as pd

from agents import Coordinator
from agents.data_utils import MODEL_DIR, POLLUTANTS

hist = pd.read_csv(MODEL_DIR / "history_city_day.csv.gz", parse_dates=["Date"])
coord = Coordinator.load()
passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAILED: {name}"
    passed += 1
    print(f"  ok  {name}")


def window(city, end):
    h = hist[(hist.City == city) & (hist.Date <= end)].tail(14)
    return h[["Date"] + POLLUTANTS]


print("1. Forecasting agent")
f = coord.forecaster.forecast(window("Delhi", "2019-11-01"))
check("returns 3 days", len(f["forecast"]) == 3)
check("values are positive", all(d["PM2.5"] > 0 and d["NO2"] > 0 for d in f["forecast"]))
try:
    coord.forecaster.forecast(window("Delhi", "2019-11-01").head(5))
    check("rejects short history", False)
except ValueError:
    check("rejects short history", True)

print("2. Traffic correlation agent")
t = coord.traffic
check("density prediction in data range", 0 <= t.predict_density() <= 3.5)
r = [t.traffic_reduction(m) for m in ["peak_restriction", "odd_even", "private_ban"]]
check("stronger measure -> larger traffic cut", r[0] < r[1] < r[2])
e = t.effect_of_reduction(150, 60, 80, 0.3)
check("reduction lowers PM2.5", e["PM2.5_after"] < 150)

print("3. Health alert agent")
low = coord.alert.assess({"PM2.5": 20, "NO2": 15, "NOx": 20, "CO": 0.5, "SO2": 8, "O3": 30},
                         22, 15, "2019-07-15")
high = coord.alert.assess({"PM2.5": 280, "NO2": 80, "NOx": 120, "CO": 3, "SO2": 20, "O3": 30},
                          300, 85, "2019-11-05")
check("clean day -> low probability", low["prob_poor_or_worse"] < 0.3 and low["level"] == 0)
check("smog day -> emergency level", high["level"] == 3)

print("4. Coordinator (full pipeline)")
smog = coord.run(window("Delhi", "2019-11-02"))
clean = coord.run(window("Bengaluru", "2019-08-10"))
check("pipeline messages exchanged", len(smog["messages"]) >= 5)
check("Delhi smog -> restriction ordered", smog["decision"]["measure"] != "none")
check("Bengaluru monsoon -> no restriction", clean["decision"]["measure"] == "none")
print(f"\nDelhi 2019-11-02 -> {smog['alert']['level_name']}, measure: {smog['decision']['label']}")
print(f"Bengaluru 2019-08-10 -> {clean['alert']['level_name']}, measure: {clean['decision']['label']}")
print(f"\nAll {passed} tests passed.")
