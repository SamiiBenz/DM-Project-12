"""
Project 12 - Environmental Monitoring & Air Quality
Interactive interface to test the agents.

    streamlit run app.py
"""
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st

from agents import Coordinator
from agents.data_utils import FIG_DIR, MODEL_DIR, POLLUTANTS, WINDOW, pm25_band
from agents.traffic_agent import MEASURES

st.set_page_config(page_title="Project 12 - Air Quality Multi-Agent System", layout="wide")

DATE_COL = {"Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD")}
LEVEL_COLORS = {0: "#008a17", 1: "#f2a600", 2: "#f47230", 3: "#ec4647"}


@st.cache_resource
def load_system():
    try:
        return Coordinator.load()
    except Exception:            # e.g. models saved with another library version
        import subprocess
        import sys
        with st.spinner("Saved models could not be loaded - retraining them (about 1-2 minutes)..."):
            subprocess.run([sys.executable, "train.py"], cwd=str(MODEL_DIR.parent), check=True)
        return Coordinator.load()


@st.cache_data
def load_history():
    return pd.read_csv(MODEL_DIR / "history_city_day.csv.gz", parse_dates=["Date"])


@st.cache_data
def load_metrics():
    return json.load(open(MODEL_DIR / "metrics.json"))


coord = load_system()
hist = load_history()
metrics = load_metrics()
traffic_cities = sorted(coord.traffic.traffic_model.named_steps["prep"]
                        .named_transformers_["cat"].categories_[0])
cats = coord.traffic.traffic_model.named_steps["prep"].named_transformers_["cat"].categories_

st.title("Environmental Monitoring & Air Quality - Multi-Agent System")
st.caption("Project 12 - Data Mining  ·  BENZETTA Sami · BOUCHATAL Zakaria · HASSINE Imane")

tab_pipe, tab_fc, tab_tr, tab_al, tab_perf, tab_help = st.tabs(
    ["Full pipeline", "Forecasting agent (LSTM)", "Traffic agent (Linear Reg.)",
     "Alert agent (Logistic Reg.)", "Model performance", "How it works"])


def level_box(level, name, advice):
    st.markdown(
        f"<div style='padding:14px;border-radius:8px;border-left:8px solid {LEVEL_COLORS[level]};"
        f"background:rgba(128,128,128,0.08)'><b style='font-size:1.15em'>{name}</b><br>{advice}</div>",
        unsafe_allow_html=True)


def traffic_context(key):
    with st.expander("Traffic context used by the traffic agent (Urban Traffic Density dataset)"):
        c1, c2, c3, c4 = st.columns(4)
        return {"city": c1.selectbox("Traffic city profile", cats[0], index=list(cats[0]).index("MetropolisX"), key=key + "c"),
                "weather": c2.selectbox("Weather", cats[2], index=list(cats[2]).index("Clear"), key=key + "w"),
                "economy": c3.selectbox("Economic condition", cats[3], index=list(cats[3]).index("Stable"), key=key + "e"),
                "day": c4.selectbox("Day of week", cats[4], index=list(cats[4]).index("Monday"), key=key + "d")}


# ===================================================================== full pipeline
with tab_pipe:
    st.subheader("Run all agents together")
    st.write("Choose a city and a date from the dataset (the last 14 days are loaded "
             "automatically), or type your own measurements. You can edit any value in the "
             "table before running.")
    mode = st.radio("Input source", ["From the dataset", "Manual input"], horizontal=True)
    if mode == "From the dataset":
        c1, c2 = st.columns(2)
        city = c1.selectbox("City", sorted(hist.City.unique()), index=sorted(hist.City.unique()).index("Delhi"))
        hc = hist[hist.City == city]
        d = c2.date_input("Today (last observed day)", value=pd.Timestamp("2019-11-02").date()
                          if city == "Delhi" else hc.Date.max().date() - timedelta(days=4),
                          min_value=hc.Date.min().date() + timedelta(days=WINDOW),
                          max_value=hc.Date.max().date())
        win = hc[hc.Date <= pd.Timestamp(d)].tail(WINDOW)[["Date"] + POLLUTANTS].reset_index(drop=True)
    else:
        city = st.selectbox("City (used for the restriction context only)", sorted(hist.City.unique()))
        base = st.number_input("Typical PM2.5 for the template (µg/m³)", 5.0, 600.0, 120.0)
        days = pd.date_range(end=pd.Timestamp.today().normalize(), periods=WINDOW)
        rng = np.random.RandomState(1)
        win = pd.DataFrame({"Date": days,
                            "PM2.5": np.round(base * (1 + 0.15 * rng.randn(WINDOW)).clip(0.3), 1),
                            "NO2": 40.0, "NO": 20.0, "NOx": 45.0, "CO": 1.5, "SO2": 12.0, "O3": 35.0})
    win = st.data_editor(win, num_rows="fixed", width="stretch", key=f"ed_{mode}", hide_index=True,
                         column_config=DATE_COL)
    ctx = traffic_context("pipe")

    if st.button("Run the multi-agent system", type="primary"):
        res = coord.run(win, city_ctx=ctx)
        fc, al, dec = res["forecast"], res["alert"], res["decision"]
        for wmsg in fc["warnings"]:
            st.warning(wmsg)
        st.markdown("### Result")
        level_box(al["level"], al["level_name"], al["advice"])
        c1, c2, c3 = st.columns(3)
        d1 = fc["forecast"][0]
        c1.metric("Tomorrow PM2.5 (forecast)", f"{d1['PM2.5']} µg/m³")
        c1.caption(f"AQI band: {d1['PM2.5_band']}")
        c2.metric("Tomorrow NO2 (forecast)", f"{d1['NO2']} µg/m³")
        c3.metric("Probability AQI 'Poor' or worse", f"{100 * al['prob_poor_or_worse']:.1f} %")

        st.markdown(f"**Decision of the coordinator:** {dec['label']}  \n*{dec['reason']}*")
        if dec["measure"] != "none":
            e = dec["expected"]
            st.write(f"Expected effect: traffic −{e['traffic_reduction_%']} %, "
                     f"PM2.5 {d1['PM2.5']} → **{e['PM2.5_after']} µg/m³**, "
                     f"NO2 {d1['NO2']} → **{e['NO2_after']} µg/m³**")

        l, r = st.columns([1, 1])
        with l:
            st.markdown("**History and 3-day forecast (PM2.5)**")
            chart = pd.DataFrame({"Measured": win.set_index("Date")["PM2.5"].astype(float)})
            f = pd.DataFrame(fc["forecast"])
            f.index = pd.to_datetime(f["date"])
            chart = chart.reindex(chart.index.union(f.index))
            chart["LSTM forecast"] = np.nan
            chart.loc[chart.index[len(win) - 1], "LSTM forecast"] = chart["Measured"].iloc[len(win) - 1]
            chart.loc[f.index, "LSTM forecast"] = f["PM2.5"].values
            if mode == "From the dataset":
                real = hc.set_index("Date")["PM2.5"].reindex(f.index)
                if real.notna().any():
                    chart.loc[f.index, "Measured"] = real.values
            st.line_chart(chart, color=["#257de0", "#f47230"])
            ft = pd.DataFrame(fc["forecast"]).rename(columns={"date": "Date", "PM2.5_band": "PM2.5 band"})
            if mode == "From the dataset":
                ft["Real PM2.5 (dataset)"] = hc.set_index("Date")["PM2.5"].reindex(pd.to_datetime(ft["Date"])).round(1).values
            st.dataframe(ft, hide_index=True, width="stretch")
        with r:
            st.markdown("**Restriction options evaluated by the traffic agent**")
            mt = pd.DataFrame(res["traffic"]["measures"]).T[
                ["label", "traffic_reduction_%", "PM2.5_after", "PM2.5_drop", "NO2_after"]]
            mt.columns = ["Measure", "Traffic cut %", "PM2.5 after", "PM2.5 drop", "NO2 after"]
            st.dataframe(mt, hide_index=True, width="stretch")
            st.caption(f"Part of tomorrow's PM2.5 linked to traffic NOx: "
                       f"{res['traffic']['traffic_part_of_PM2.5']} µg/m³")
        with st.expander("Messages exchanged between the agents"):
            for i, m in enumerate(res["messages"], 1):
                st.markdown(f"**{i}. {m['sender']} → {m['receiver']}**")
                st.json(m["content"], expanded=False)

# ===================================================================== forecasting
with tab_fc:
    st.subheader("Forecasting Agent - LSTM")
    st.write("Input: 14 consecutive days of daily pollutant concentrations. "
             "Output: PM2.5 and NO2 for the next 3 days.")
    c1, c2 = st.columns(2)
    city_f = c1.selectbox("City", sorted(hist.City.unique()), key="fc_city",
                          index=sorted(hist.City.unique()).index("Delhi"))
    hcf = hist[hist.City == city_f]
    d_f = c2.date_input("Last observed day", value=hcf.Date.max().date() - timedelta(days=30),
                        min_value=hcf.Date.min().date() + timedelta(days=WINDOW),
                        max_value=hcf.Date.max().date(), key="fc_date")
    w_f = hcf[hcf.Date <= pd.Timestamp(d_f)].tail(WINDOW)[["Date"] + POLLUTANTS].reset_index(drop=True)
    w_f = st.data_editor(w_f, width="stretch", key="fc_ed", hide_index=True, column_config=DATE_COL)
    if st.button("Forecast", key="fc_btn"):
        try:
            out = coord.forecaster.forecast(w_f)
            for wmsg in out["warnings"]:
                st.warning(wmsg)
            ft = pd.DataFrame(out["forecast"])
            ft["Real PM2.5"] = hcf.set_index("Date")["PM2.5"].reindex(pd.to_datetime(ft["date"])).round(1).values
            ft["Real NO2"] = hcf.set_index("Date")["NO2"].reindex(pd.to_datetime(ft["date"])).round(1).values
            st.dataframe(ft, hide_index=True, width="stretch")
        except ValueError as err:
            st.error(str(err))

# ===================================================================== traffic
with tab_tr:
    st.subheader("Traffic Correlation Agent - Linear Regression")
    st.markdown("**(A) Traffic density model** - predicts traffic density from the traffic conditions.")
    c = st.columns(4)
    tc = c[0].selectbox("City", cats[0], key="t1")
    tv = c[1].selectbox("Vehicle type", cats[1], key="t2")
    tw = c[2].selectbox("Weather", cats[2], key="t3")
    te_ = c[3].selectbox("Economic condition", cats[3], key="t4")
    c = st.columns(4)
    td = c[0].selectbox("Day of week", cats[4], key="t5")
    th = c[1].slider("Hour of day", 0, 23, 8, key="t6")
    tp = c[2].checkbox("Peak hour", value=th in (7, 8, 17, 18), key="t7")
    tev = c[3].checkbox("Random event occurred", key="t8")
    dens = coord.traffic.predict_density(tc, tv, tw, te_, td, th, int(tp), int(tev))
    st.metric("Predicted traffic density", f"{dens:.3f}")

    st.divider()
    st.markdown("**(B) Effect of a traffic restriction on pollution**")
    c = st.columns(4)
    pm = c[0].number_input("PM2.5 (µg/m³)", 0.0, 1000.0, 180.0, key="t9")
    no2 = c[1].number_input("NO2 (µg/m³)", 0.0, 500.0, 50.0, key="t10")
    nox = c[2].number_input("NOx (ppb)", 0.0, 800.0, 60.0, key="t11")
    meas = c[3].selectbox("Measure", list(MEASURES) + ["custom"],
                          format_func=lambda k: MEASURES[k]["label"] if k in MEASURES else "Custom % reduction")
    if meas == "custom":
        red = st.slider("Traffic reduction (%)", 0, 100, 30) / 100
    else:
        red = coord.traffic.traffic_reduction(meas, city=tc, weather=tw, economy=te_, day=td)
    e = coord.traffic.effect_of_reduction(pm, no2, nox, red)
    c = st.columns(4)
    c[0].metric("Traffic reduction", f"{e['traffic_reduction_%']} %")
    c[1].metric("PM2.5 linked to traffic", f"{coord.traffic.traffic_part_of_pm25(nox):.1f}")
    c[2].metric("PM2.5 after", f"{e['PM2.5_after']}", f"-{e['PM2.5_drop']}", delta_color="inverse")
    c[3].metric("NO2 after (upper bound)", f"{e['NO2_after']}")
    st.caption(f"Pollution model: PM2.5 = {coord.traffic.nox_coef:.3f} × NOx + city effect + month effect. "
               "Assumption: traffic NOx changes in proportion to traffic density.")

# ===================================================================== alert
with tab_al:
    st.subheader("Health Alert Agent - Logistic Regression")
    st.write("Input: today's measurements + tomorrow's forecast. Output: probability that "
             "tomorrow's AQI is 'Poor' or worse (AQI > 200) and the alert level.")
    c = st.columns(3)
    vals = {}
    defaults = {"PM2.5": 110.0, "NO2": 45.0, "NOx": 50.0, "CO": 1.4, "SO2": 14.0, "O3": 35.0}
    for i, k in enumerate(defaults):
        vals[k] = c[i % 3].number_input(f"Today {k}", 0.0, 1000.0, defaults[k], key="a" + k)
    c = st.columns(3)
    fpm = c[0].number_input("Forecast PM2.5 tomorrow", 0.0, 1000.0, 120.0)
    fno2 = c[1].number_input("Forecast NO2 tomorrow", 0.0, 500.0, 45.0)
    adate = c[2].date_input("Tomorrow's date", value=pd.Timestamp("2019-11-15").date())
    a = coord.alert.assess(vals, fpm, fno2, adate)
    st.metric("Probability of 'Poor' or worse", f"{100 * a['prob_poor_or_worse']:.1f} %")
    level_box(a["level"], a["level_name"], a["advice"])
    st.caption(f"Forecast PM2.5 band: {pm25_band(fpm)}. Levels: 0 if p<30 %, 1 if p≥30 %, "
               "2 if p≥60 %, 3 if forecast PM2.5 > 250 µg/m³ (Severe).")

# ===================================================================== performance
with tab_perf:
    st.subheader("Test-set results (1 Jul 2019 - 1 Jul 2020, never seen in training)")
    fm = pd.DataFrame(metrics["forecast"]["test"]).T.round(3)
    fm.columns = ["MAE", "RMSE", "R²", "Persistence MAE", "Persistence R²"]
    st.markdown("**LSTM forecasting agent**")
    st.dataframe(fm, width="stretch")
    am = metrics["alert"]
    st.markdown("**Logistic-regression alert agent**")
    st.dataframe(pd.DataFrame({
        "Logistic regression": [am["accuracy"], am["precision"], am["recall"], am["f1"], am["roc_auc"]],
        "Baseline (tomorrow = today)": [am["baseline_accuracy"], np.nan, am["baseline_recall"], am["baseline_f1"], np.nan]},
        index=["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]).round(3), width="stretch")
    tm = metrics["traffic"]
    st.markdown("**Linear-regression traffic agent**")
    st.write(f"Traffic density model: R² = {tm['traffic_r2']:.3f}, MAE = {tm['traffic_mae']:.3f} (20 % hold-out).  \n"
             f"Pollution model: NOx coefficient = {tm['nox_coef']:.3f}; R² train = {tm['pollution_r2_train']:.3f}, "
             f"R² test (cities seen in training) = {tm['pollution_r2_test_seen_cities']:.3f}.")
    cols = st.columns(2)
    figs = ["lstm_delhi_test.png", "lstm_loss.png", "alert_roc.png", "alert_confusion.png",
            "traffic_profile.png", "pm25_vs_nox.png", "lockdown_change.png", "lstm_scatter.png"]
    for i, f in enumerate(figs):
        if (FIG_DIR / f).exists():
            cols[i % 2].image(str(FIG_DIR / f), width="stretch")

# ===================================================================== help
with tab_help:
    st.markdown("""
### Architecture
1. **Forecasting Agent (LSTM)** - reads 14 days of PM2.5, NO2, NO, NOx, CO, SO2, O3 and forecasts PM2.5 and NO2 for the next 3 days.
2. **Health Alert Agent (Logistic Regression)** - uses today's values + the LSTM forecast to estimate the probability that tomorrow's AQI is *Poor* or worse, then sets an alert level 0-3.
3. **Traffic Correlation Agent (Linear Regression)** - (A) models traffic density from traffic conditions, (B) links PM2.5 to traffic NOx, and computes the effect of each restriction measure.
4. **Coordinator Agent** - collects the messages, picks the lightest restriction that brings PM2.5 below 90 µg/m³ within what the alert level allows, and publishes the plan.

### Suggested tests
* Delhi, 2019-11-02 (post-Diwali smog) → Level 3, strongest restriction.
* Bengaluru, 2019-08-10 (monsoon) → Level 0, no restriction.
* Mumbai, 2019-12-15 → Level 1 advisory.
* Manual input: set the template PM2.5 to 30 then to 300 and compare.
""")
