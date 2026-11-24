import json
cells=[]
def md(t): cells.append({"cell_type":"markdown","metadata":{},"source":t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":t.strip("\n").splitlines(True)})

md("""# Project 12 - Environmental Surveillance & Air Quality
**Multi-agent system that predicts fine-particle pollution peaks and coordinates restriction measures.**

| Member | Part | What this member built |
|---|---|---|
| BENZETTA Sami | Part A | Data layer + **Linear Regression** (PM2.5 vs traffic volume) |
| BOUCHATAL Zakaria | Part B | **LSTM** forecasting of PM2.5 and NO2 |
| HASSINE Imane | Part C | **Logistic Regression** health alerts + Coordinator agent + interactive interface |

**How to run:** `Kernel > Restart & Run All`. The last section starts the interactive interface.

> **Data.** DEAP dataset (Bhattacharyya, Nag, Ghosh, IJCAI 2022; free, MIT licence): daily air quality (PM2.5, NO2), weather and **real traffic** (county vehicle-miles from the US Bureau of Transportation Statistics) for US cities, 2019-01-01 to 2020-12-11. We keep the 31 cities with at least 600 usable days.
> PM2.5 in this file is expressed in **US AQI points** (whole numbers, maximum 507), not in ug/m3: this is our reading of the data, not stated by the authors.""")

code("""import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
from src import data, models, viz
from src.agents import AirQualitySystem
print("Setup OK")""")

md("""---
# PART A - Data and Linear Regression (BENZETTA Sami)
## A1. Load and inspect the data""")
code("""raw = data.load_raw()
print("Raw file:", raw.shape, "| cities:", raw["City"].nunique(), "| from", raw["Date"].min().date(), "to", raw["Date"].max().date())
print("Cities kept (>= %d days with PM2.5, NO2 and traffic):" % data.MIN_DAYS, len(data.select_cities(raw)))
display(raw[["Date","City","pm25_median","no2_median","temperature_median","humidity_median","wind-speed_median","mil_miles"]].head())
print("\\nMissing values (%) in the raw file:")
display((raw[["pm25_median","no2_median","temperature_median","humidity_median","wind-speed_median","mil_miles"]].isna().mean() * 100).round(1))""")
md("""## A2. Cleaning
Steps: keep the 31 cities -> set physically impossible values to missing (e.g. pressure 0, wind 119, NO2 above 80) -> fill gaps per city by interpolation (gaps of at most 7 days) -> traffic index = county vehicle-miles / the city median (1.0 = typical day) -> add seasonal features (sin/cos of the day of the year).""")
code("""df = data.load_clean()
print(df.shape, "| missing values left:", int(df.isna().sum().sum()))
display(df.groupby("City")[["PM2.5","NO2","Traffic_Index"]].describe().round(1).T)""")
code("""viz.fig_overview(df); plt.show()""")
md("""## A3. Linear regression - effect of traffic on PM2.5
Model: `PM2.5 = b0 + b1*Traffic + weather + seasonal terms + city dummies`. The extra terms stop traffic from "stealing" an effect that is really due to weather, winter or the city. The model is trained on the **training period only**.

**Rule used by the system:** the traffic coefficient is used for what-if estimates only if it is positive and significant (t > 2). Otherwise the Coordinator uses an explicit assumption instead (20% of PM2.5 attributed to road traffic, parameter `TRAFFIC_SHARE` in `src/agents.py`).""")
code("""system = AirQualitySystem(retrain=True)      # trains LSTM + logistic regression + linear regression
ta = system.traffic
print(f"Traffic coefficient b1 = {ta.beta:.2f} +/- {ta.beta_se:.2f} AQI points of PM2.5 per +1.0 of traffic index (t = {ta.t_stat:.2f})")
print("Significant positive effect found?", ta.data_driven, "-> if False, the Coordinator uses the assumed traffic share instead")
print(f"Global correlation r = {ta.corr:.2f} | R2 (train) = {ta.r2_train:.2f} | R2 (test) = {system.metrics['traffic']['test']['r2']:.2f}")
viz.fig_traffic(df[df['Date'] < system.val_start], ta); plt.show()""")

md("""---
# PART B - LSTM forecasting (BOUCHATAL Zakaria)
## B1. Supervised windows and chronological split
Each sample = the last **14 days** of [PM2.5, NO2, traffic index, temperature, humidity, wind, sin(doy), cos(doy)] -> PM2.5 and NO2 of the **next day**. The split is *chronological* (60% / 20% / 20%) because shuffling would leak the future into training.""")
code("""print("samples:", system.metrics["n_samples"])
print("input shape:", system.X.shape, "-> target shape:", system.Y.shape)
print("test period starts:", pd.Timestamp(system.cutoff).date())""")
md("""## B2. The LSTM (written from scratch in NumPy)
`src/models.py` implements the LSTM cell (input/forget/cell/output gates), back-propagation through time, the Adam optimiser, gradient clipping and early stopping. The network learns the **change** with respect to today's value, so it can only improve on the naive "tomorrow = today" forecast.
First, we check that the hand-written gradients are correct (finite-difference test):""")
code("""print("max relative gradient error:", models.gradient_check())""")
code("""system.metrics["lstm_history"] = json.load(open("models/lstm_history.json"))   # curve of the last training run
viz.fig_loss(system.metrics["lstm_history"]); plt.show()""")
md("## B3. Evaluation against the persistence baseline (test period)")
code("""t = system.metrics["test"]
res = pd.DataFrame({
  "PM2.5 LSTM": t["pm25"], "PM2.5 persistence": t["persistence_pm25"],
  "NO2 LSTM": t["no2"], "NO2 persistence": t["persistence_no2"]}).T.round(3)
display(res)""")
code("""viz.fig_forecast(system); plt.show()
viz.fig_scatter(system); plt.show()""")

md("""---
# PART C - Health alerts, Coordinator and Interface (HASSINE Imane)
## C1. Logistic regression - will tomorrow's PM2.5 reach 51 AQI points?
Inputs: LSTM forecast (PM2.5, NO2), today's PM2.5, traffic, weather, season. The decision threshold is tuned on the validation set to maximise F1. (We first tried F2, which favours recall; it produced many false alarms on the test period, so we switched to F1 - a choice made after seeing that test result.)""")
code("""a = system.metrics["alert_test"]; b = system.metrics["alert_baseline_persistence"]
display(pd.DataFrame({"Logistic (tuned thr.)": a, "Logistic (thr. 0.5)": system.metrics["alert_test_at_0.5"], "Baseline: today>=51": b}).round(3))
viz.fig_alert(system); plt.show()""")
md("""## C2. Coordinator agent - choosing the restriction level
The Coordinator takes the lightest level that is expected to bring PM2.5 under 51 AQI points. The benefit of cutting traffic (5% / 25% / 40% for yellow / orange / red) is estimated with the regression coefficient when it is significant, otherwise with the **assumption** that traffic causes 20% of PM2.5. If traffic cuts alone cannot be enough, it escalates according to the severity of the forecast.""")
code("""city = "denver"; day = [d for d in system.available_dates(city) if d >= "2020-09-10"][0]   # a smoky September day
r = system.run(city, day)
print(f"{city} on {day} -> forecast PM2.5 {r['forecast']['pm25']:.0f}, alert probability {r['alert']['prob']:.0%}")
print("DECISION:", r["decision"]["label"], "-", r["decision"]["measures"])
print()
for m in r["messages"]: print(f"[{m['sender']} -> {m['to']}] {m['text']}")""")
code("""# What-if: simulate a smog episode by overriding today's measurements
day_x = [d for d in system.available_dates("denver") if d >= "2020-10-15"][0]
r = system.run("denver", day_x, overrides={"pm25": 160, "no2": 20})
print(r["decision"]["label"], "| forecast PM2.5:", round(r["forecast"]["pm25"]), "| probability:", round(r["alert"]["prob"], 2))""")

md("""---
# Interactive interface
Run the next cell, then open the link. The page lets you choose a city and a date, optionally override today's measurements, and see the forecast, the alert probability, the chosen restriction level and the messages between the agents.
(Outside Jupyter you can also run `python run_app.py`.)""")
code("""from src.app import serve
srv = serve(8050, system=system, block=False)
import webbrowser; webbrowser.open("http://127.0.0.1:8050")
# To stop the interface:  srv.shutdown()""")
md("""## Optional: widgets version (inside the notebook)
Works if `ipywidgets` is installed (it is included in Anaconda).""")
code("""try:
    import ipywidgets as w
    from IPython.display import display, clear_output
    city_w = w.Dropdown(options=system.data.cities, description="City")
    date_w = w.Dropdown(options=system.available_dates(system.data.cities[0]), description="Date")
    pm_w = w.FloatText(value=0, description="PM2.5 override (0=none)")
    out = w.Output()
    city_w.observe(lambda c: setattr(date_w, "options", system.available_dates(c["new"])), names="value")
    def go(_):
        with out:
            clear_output(); r = system.run(city_w.value, date_w.value, {"pm25": pm_w.value or None})
            print(f"Forecast PM2.5: {r['forecast']['pm25']:.0f} | alert probability: {r['alert']['prob']:.0%}")
            print("DECISION:", r["decision"]["label"]); print(r["decision"]["measures"])
    btn = w.Button(description="Run agents", button_style="primary"); btn.on_click(go)
    display(w.VBox([city_w, date_w, pm_w, btn, out]))
except ImportError:
    print("ipywidgets not installed - use the web interface above.")""")

md("""---
# Limits and honest conclusions (see the report for numbers)
* **Traffic is county-level and the effect is not identifiable here.** The regression gives no usable positive effect (the coefficient is even negative), because traffic fell in spring 2020 while wildfire smoke raised PM2.5 in the west. The 20% traffic share and the 5/25/40% cuts per level are **assumptions**, not results.
* **Only 2 years of data.** The model has seen each season at most twice; the test period (Aug-Dec 2020) contains the western wildfires, so it differs from the training period (alerts: 15% of test days vs 7% of validation days).
* The LSTM improves on "tomorrow = today" (clearly for PM2.5 R2 and NO2), but the alert model **does not beat** the "today >= 51" baseline in F1; it only ranks days better (AUC).
* PM2.5 units are our interpretation (AQI points); NO2 has 34% missing values in the raw file.
* Possible improvements: more years of data, meteorological forecasts as inputs, a per-city model, GRU/Transformer comparison.""")

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb,open("Project12_Air_Quality.ipynb","w"),indent=1)
