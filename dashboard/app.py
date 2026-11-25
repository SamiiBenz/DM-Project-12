"""
dashboard/app.py - Streamlit dashboard (demonstration)
======================================================
Part: decision and demonstration (HASSINE Imane)

    streamlit run dashboard/app.py

Every value shown comes from the real data (EPA / UCI / Kaggle India) and from
the real results of the models and agents. No data is made up.
Reminder: these are HISTORICAL data (2013-2018), not real time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

st.set_page_config(page_title="Air quality - Multi-agent system", page_icon="🌫️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {background: #f5f8fb; border: 1px solid #e1e8ef; border-radius: 10px; padding: 10px 14px;}
.badge {display:inline-block;padding:4px 12px;border-radius:14px;font-weight:600;color:white}
.note {font-size:0.85rem;color:#5b6b7a}
</style>""", unsafe_allow_html=True)
LEVEL_COLORS = {"Low": "#27ae60", "Moderate": "#f39c12", "High": "#c0392b", "Undetermined": "#7f8c8d"}
PM, NO2, TR, PRED = "#1f5f8b", "#c0392b", "#27ae60", "#e67e22"
DEFAULT_TIME = "2018-01-05 02:00"


# ---------------------------------------------------------------------------
@st.cache_data
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_dataset():
    from common.dataset import load_full_dataset
    return load_full_dataset()


@st.cache_data
def load_predictions():
    p = config.PREDICTIONS_FILE
    return pd.read_csv(p, parse_dates=["datetime", "origin_time"]) if p.exists() else None


@st.cache_resource
def get_system():
    from multi_agent.system import MultiAgentSystem
    return MultiAgentSystem()


def badge(label: str) -> str:
    return f"<span class='badge' style='background:{LEVEL_COLORS.get(label, '#7f8c8d')}'>{label}</span>"


def name(c: str) -> str:
    return {"pm25": "PM2.5", "no2": "NO2", "pm25_fwd24": "PM2.5 mean, next 24 h",
            "no2_fwd24max": "NO2 max, next 24 h"}.get(c, c)


def metric_rows(block: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Target": name(c), "Model": k, **v} for c in block for k, v in block[c].items() if k != "n_test"])


metrics = load_json(str(config.METRICS_FILE))
eda = load_json(str(config.EDA_FILE))
if metrics is None or not config.LSTM_MODEL_FILE.exists():
    st.error("Models not trained. Run: `python main.py eda` then `python main.py train`.")
    st.stop()
df = load_dataset()
preds = load_predictions()

st.sidebar.title("🌫️ Air quality")
st.sidebar.caption("Multi-agent system - Project 12")
PAGES = ["1. Overview", "2. Monitoring", "3. LSTM forecast", "4. Traffic analysis",
         "5. Risk classification", "6. Agents", "7. Recommendations"]
# Optional URL parameters (demonstration): ?page=7&scenario=severe_episode&time=2018-03-06%2008:00
qp = st.query_params
page = st.sidebar.radio("Navigation", PAGES, index=max(0, min(6, int(qp.get("page", 1)) - 1)))
st.sidebar.markdown("---")
st.sidebar.markdown("<div class='note'>EPA near-road station 27-053-0962 (Minneapolis) · "
                    "UCI traffic counter on the I-94. Historical data "
                    f"{df.index.min():%Y-%m} to {df.index.max():%Y-%m}.</div>", unsafe_allow_html=True)

# ===========================================================================
if page.startswith("1"):
    st.title("Overview")
    st.caption("Environmental surveillance and air quality forecasting - real EPA AQS, UCI and Kaggle data")
    c = st.columns(5)
    c[0].metric("Hours analysed", f"{len(df):,}")
    c[1].metric("Mean PM2.5", f"{df.pm25.mean():.1f} ug/m3")
    c[2].metric("Mean NO2", f"{df.no2.mean():.1f} ppb")
    c[3].metric("Hours in a 'High' 24 h block", f"{(df.risk == 2).mean():.1%}")
    c[4].metric("Mean traffic (veh./h)", f"{df.traffic_volume.mean():.0f}")
    st.subheader("Model results (test period, 2018)")
    L, L24, G = metrics["lstm"]["test_metrics"], metrics["lstm_24h"]["test_metrics"], metrics["logistic"]
    c = st.columns(4)
    c[0].metric("LSTM next hour - RMSE NO2", f"{L['no2']['LSTM']['RMSE']:.2f} ppb",
                f"{L['no2']['LSTM']['RMSE'] - L['no2']['Persistence']['RMSE']:+.2f} vs persistence", delta_color="inverse")
    c[1].metric("LSTM next 24 h - R2 PM2.5", f"{L24['pm25_fwd24']['LSTM']['R2']:.2f}",
                f"persistence {L24['pm25_fwd24']['Persistence']['R2']:.2f}", delta_color="off")
    co = metrics["linear"]["targets"]["no2"]["multiple"]["coefficients"]["traffic_k"]
    c[2].metric("Effect of +1,000 veh./h on NO2", f"+{co['coef']:.2f} ppb", f"p = {co['p_value']:.1e}", delta_color="off")
    A = G["A_with_lstm_forecast"]
    c[3].metric("Alert (next 24 h) - recall of 'High'", f"{A['alert']['recall']:.0%}",
                f"precision {A['alert']['precision']:.0%}", delta_color="off")
    st.subheader("Datasets")
    ut, ind = eda.get("urban_traffic_density", {}), eda.get("india", {})
    st.dataframe(pd.DataFrame([
        {"Dataset": "US EPA Air Quality (AQS)", "Use": f"hourly PM2.5 + NO2, station {config.STUDY_SITE}", "Status": "Used (agents)"},
        {"Dataset": "Air Quality Data in India (Kaggle)", "Use": f"{ind.get('n_cities', '?')} cities; LSTM and alert on {config.INDIA_CITY}", "Status": "Used (experiments)"},
        {"Dataset": "Urban Traffic Density (Kaggle)", "Use": f"{ut.get('n_rows', 0):,} rows, fictional cities, no dates", "Status": "Reviewed, cannot be aligned"},
        {"Dataset": "UCI Metro Interstate Traffic Volume", "Use": "real I-94 traffic, same corridor as the station", "Status": "Used (agents)"}]),
        hide_index=True, use_container_width=True)
    st.subheader("State of the system")
    sysinfo = get_system()
    st.dataframe(pd.DataFrame([a.info() for a in sysinfo.agents])[["name", "status", "listens_to", "description"]],
                 hide_index=True, use_container_width=True)
    d = df[["pm25", "no2"]].resample("W").mean()
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.pm25, name="PM2.5 (ug/m3)", line=dict(color=PM))
    fig.add_scatter(x=d.index, y=d.no2, name="NO2 (ppb)", line=dict(color=NO2))
    fig.update_layout(height=320, title="Weekly means", margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
elif page.startswith("2"):
    st.title("Air quality monitoring")
    lo, hi = df.index.min().date(), df.index.max().date()
    r = st.slider("Period", min_value=lo, max_value=hi, value=(pd.Timestamp("2018-01-01").date(), hi))
    res = st.selectbox("Aggregation", ["Hourly", "Daily", "Weekly"], index=1)
    rule = {"Hourly": None, "Daily": "D", "Weekly": "W"}[res]
    d = df.loc[str(r[0]):str(r[1]), ["pm25", "no2", "pm25_24h"]]
    if rule:
        d = d.resample(rule).mean()
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.pm25, name="PM2.5", line=dict(color=PM, width=1))
    fig.add_hline(y=config.WHO_PM25_24H, line_dash="dot", annotation_text="WHO 24 h: 15 ug/m3")
    fig.add_hline(y=config.AQI_PM25_BREAKPOINTS[1], line_dash="dash", line_color="#999", annotation_text="AQI Good: 9 ug/m3")
    fig.update_layout(height=320, title="PM2.5 (ug/m3)", margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.no2, name="NO2", line=dict(color=NO2, width=1))
    fig.add_hline(y=config.AQI_NO2_BREAKPOINTS[1], line_dash="dash", line_color="#999", annotation_text="AQI Good: 53 ppb")
    fig.update_layout(height=320, title="NO2 (ppb)", margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    m = df.groupby(df.index.month)[["pm25", "no2"]].mean()
    c1.plotly_chart(px.line(m, markers=True, title="Monthly seasonality",
                            labels={"index": "Month", "value": "Concentration"}), use_container_width=True)
    h = df.groupby(df.index.hour)[["pm25", "no2"]].mean()
    c2.plotly_chart(px.line(h, markers=True, title="Mean hourly profile",
                            labels={"index": "Hour", "value": "Concentration"}), use_container_width=True)

# ===========================================================================
elif page.startswith("3"):
    st.title("Forecasting PM2.5 and NO2 (LSTM)")
    st.caption("Part of BOUCHATAL Zakaria - two LSTMs: next hour, and next 24 hours (used by the alert)")
    L = metrics["lstm"]
    st.subheader("Next-hour model")
    st.caption(f"Input window {L['window_hours']} h · {len(L['features'])} variables · "
               f"{L['n_params']} parameters · {L['epochs_run']} epochs · test sequences: {L['n_sequences']['test']}")
    st.dataframe(metric_rows(L["test_metrics"]).round(3), hide_index=True, use_container_width=True)
    if preds is not None:
        p = preds[preds.split == "test"].set_index("datetime")
        days = st.slider("Days shown", 3, 60, 14)
        end = st.date_input("End of the period", value=p.index.max().date(),
                            min_value=p.index.min().date(), max_value=p.index.max().date())
        w = p.loc[pd.Timestamp(end) - pd.Timedelta(days=days): pd.Timestamp(end) + pd.Timedelta(hours=23)]
        for c, col, u in [("pm25", PM, "ug/m3"), ("no2", NO2, "ppb")]:
            fig = go.Figure()
            fig.add_scatter(x=w.index, y=w[c + "_true"], name="Measured", line=dict(color=col, width=1.2))
            fig.add_scatter(x=w.index, y=w[c + "_pred"], name="Forecast (t+1 h)", line=dict(color=PRED, width=1, dash="dash"))
            thr = L["peak_detection"][c]["threshold_p90_train"]
            fig.add_hline(y=thr, line_dash="dot", annotation_text=f"Peak threshold (P90) = {thr:g}")
            pk = w[w[c + "_pred"] > thr]
            fig.add_scatter(x=pk.index, y=pk[c + "_pred"], mode="markers", name="Forecast peak", marker=dict(color="black", size=5))
            fig.update_layout(height=330, title=f"{name(c)} ({u})", margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Peak detection** (peak = above the 90th percentile of the training period)")
    st.dataframe(pd.DataFrame(L["peak_detection"]).T.round(3), use_container_width=True)
    st.subheader("Next-24-hour model")
    st.dataframe(metric_rows(metrics["lstm_24h"]["test_metrics"]).round(3), hide_index=True, use_container_width=True)
    if preds is not None:
        q = preds[(preds.split == "test") & (preds.origin_time.dt.hour == 8)].set_index("origin_time")
        fig = go.Figure()
        fig.add_scatter(x=q.index, y=q["pm25_fwd24_true"], name="Measured", line=dict(color=PM, width=1.2))
        fig.add_scatter(x=q.index, y=q["pm25_fwd24_pred"], name="LSTM forecast", line=dict(color=PRED, width=1, dash="dash"))
        fig.add_hline(y=config.WHO_PM25_24H, line_dash="dot", annotation_text="WHO 24 h: 15")
        fig.update_layout(height=330, title="Mean PM2.5 of the next 24 h, forecast made each day at 08:00 (ug/m3)",
                          margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    st.subheader(f"LSTM experiment on {config.INDIA_CITY} (Air Quality Data in India, no traffic)")
    LD = metrics["lstm_delhi"]
    st.dataframe(metric_rows(LD["test_metrics"]).round(2), hide_index=True, use_container_width=True)
    st.caption(f"Test: {LD['splits']['test'][0][:10]} to {LD['splits']['test'][1][:10]} · units ug/m3 (CPCB)")

# ===========================================================================
elif page.startswith("4"):
    st.title("Traffic and pollution (linear regression)")
    st.caption("Part of BENZETTA Sami")
    lin = metrics["linear"]
    c1, c2 = st.columns(2)
    for col, t in [(c1, "no2"), (c2, "pm25")]:
        x = lin["targets"][t]
        col.subheader(name(t))
        co = x["multiple"]["coefficients"]["traffic_k"]
        col.metric("Effect of +1,000 veh./h (multiple model)", f"{co['coef']:+.3f} {x['unit']}",
                   f"p = {co['p_value']:.2g} -> {'significant' if co['p_value'] < 0.05 else 'not significant'}",
                   delta_color="off")
        col.dataframe(pd.DataFrame(x["multiple"]["coefficients"]).T.round(4), use_container_width=True)
        col.caption(f"Train R2: simple {x['simple']['r2_train']:.3f} · multiple {x['multiple']['r2_train']:.3f} - "
                    f"test R2 (multiple) {x['multiple']['test']['R2']:.3f}")
    d = df[["traffic_volume", "no2", "pm25"]].dropna().sample(5000, random_state=0)
    t = st.radio("Pollutant", ["no2", "pm25"], horizontal=True, format_func=name)
    st.plotly_chart(px.scatter(d, x="traffic_volume", y=t, opacity=0.25, trendline="ols",
                               title="Scatter plot (sample of 5,000 hours)",
                               color_discrete_sequence=[NO2 if t == "no2" else PM]), use_container_width=True)
    prof = df.groupby(df.index.hour)[["traffic_volume", "no2"]].mean()
    fig = go.Figure()
    fig.add_bar(x=prof.index, y=prof.traffic_volume, name="Traffic (veh./h)", marker_color=TR, opacity=0.5)
    fig.add_scatter(x=prof.index, y=prof.no2, name="NO2 (ppb)", yaxis="y2", line=dict(color=NO2))
    fig.update_layout(height=330, title="Hourly profile: westbound I-94 traffic and NO2",
                      yaxis2=dict(overlaying="y", side="right"), margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.info("Correlation is not causation: the regression measures a statistical association, with weather "
            "and calendar held constant. The counter only measures the westbound direction of the I-94.")

# ===========================================================================
elif page.startswith("5"):
    st.title("Risk classification for the next 24 hours (logistic regression)")
    st.caption("Part of HASSINE Imane")
    G = metrics["logistic"]
    st.markdown("**Categories of a 24-hour block**: Low = EPA AQI 'Good' for mean PM2.5 and max NO2 · "
                "High = mean PM2.5 > 15 ug/m3 (WHO 2021) or max NO2 > 100 ppb · Moderate = in between. "
                "At hour t the model predicts the category of t+1 .. t+24.")
    rows = []
    for k, label in [("A_with_lstm_forecast", "A - logistic + LSTM forecast (system)"),
                     ("B_observations_only", "B - logistic, observations only"),
                     ("persistence", "Reference: persistence (last 24 h)")]:
        v = G[k]
        rows.append({"Model": label, "Accuracy": v["accuracy"], "Macro F1": v["f1_macro"],
                     "F1 'High'": v["f1_per_class"][2], "Alert recall": v["alert"]["recall"],
                     "Alert precision": v["alert"]["precision"], "AUC 'High'": v.get("auc_high")})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)
    k = st.selectbox("Confusion matrix", ["A_with_lstm_forecast", "B_observations_only", "persistence"])
    cm = pd.DataFrame(G[k]["confusion_matrix"], index=config.RISK_LABELS, columns=config.RISK_LABELS)
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual")), use_container_width=True)
    D = metrics["logistic_delhi"]
    st.subheader(f"Alert experiment on {config.INDIA_CITY}: {D['target']}")
    st.dataframe(pd.DataFrame({"Logistic regression": D["logistic"], "Persistence": D["persistence"]}).T.round(3),
                 use_container_width=True)
    st.caption(f"AUC of the logistic regression: {D['auc']:.3f} · alert threshold {D['threshold']:.2f} (chosen on validation)")
    st.caption("Alerts are informative and are not a medical diagnosis.")

# ===========================================================================
elif page.startswith("6"):
    st.title("Monitoring of the multi-agent system")
    st.caption("Shared work - the three models integrated in six agents")
    from multi_agent.scenarios import PRESETS
    c1, c2, c3 = st.columns([2, 2, 1])
    t = c1.text_input("Historical hour analysed (2018 test period)", qp.get("time", DEFAULT_TIME))
    keys = list(PRESETS)
    sc = c2.selectbox("Scenario", keys, index=keys.index(qp.get("scenario", "historical"))
                      if qp.get("scenario", "historical") in keys else 0,
                      format_func=lambda k: PRESETS[k].name)
    if c3.button("▶ Run a cycle", type="primary") or "run" not in st.session_state:
        try:
            st.session_state["run"] = get_system().run_cycle(t, PRESETS[sc])
        except Exception as exc:  # show the error cleanly
            st.error(f"Cycle failed: {exc}")
    run = st.session_state.get("run")
    if run:
        if run["assessment"]["level"] is None:
            st.warning("Partial assessment: an agent reported an error (see the messages).")
        st.markdown(f"Cycle `{run['correlation_id']}` - data of **{run['data_time']}** - {run['note']}")
        ag = pd.DataFrame(run["agents"])[["name", "status", "listens_to", "n_activities"]]
        st.dataframe(ag, hide_index=True, use_container_width=True)
        st.subheader("Messages exchanged (processing order)")
        msgs = pd.DataFrame(run["messages"])[["msg_id", "sender", "msg_type", "data_time", "payload_keys"]]
        st.dataframe(msgs, hide_index=True, use_container_width=True)
        st.subheader("Outputs of the agents")
        for a in run["agents"]:
            with st.expander(f"{a['name']} - {a['description']}"):
                st.json(a["last_output"])

# ===========================================================================
elif page.startswith("7"):
    st.title("Overall assessment and recommendations")
    run = st.session_state.get("run")
    if not run and "scenario" in qp:
        from multi_agent.scenarios import PRESETS
        run = st.session_state["run"] = get_system().run_cycle(qp.get("time", DEFAULT_TIME), PRESETS[qp.get("scenario")])
    if not run:
        st.info("First run a cycle on the page '6. Agents'.")
        st.stop()
    a = run["assessment"]
    inp = a.get("inputs", {})
    if run["scenario"]["is_simulated"]:
        st.warning("⚠️ SIMULATED SCENARIO - the historical data were changed for the demonstration.")
    st.markdown(f"### Level: {badge(a['level_label'])} &nbsp; confidence: **{a['confidence']}**", unsafe_allow_html=True)
    c = st.columns(5)
    fc, rk = inp.get("FORECAST", {}), inp.get("RISK_ASSESSMENT", {})
    if fc:
        c[0].metric("PM2.5 forecast t+1 h", f"{fc['pm25_pred']:.1f} ug/m3")
        c[1].metric("NO2 forecast t+1 h", f"{fc['no2_pred']:.1f} ppb")
        c[2].metric("Mean PM2.5 next 24 h", f"{fc['pm25_next24_pred']:.1f} ug/m3")
    if rk:
        c[3].metric("P(High, next 24 h)", f"{rk['probabilities']['High']:.0%}")
        c[4].metric("Alert", "YES" if rk["alert"] else "no")
        if rk.get("alert_message"):
            st.error(rk["alert_message"])
    act = fc.get("actual", {}) if fc else {}
    if act.get("risk_next24") is not None and act["risk_next24"] >= 0 and not run["scenario"]["is_simulated"]:
        st.caption(f"What really happened (historical data): next-24-h category = "
                   f"{config.RISK_LABELS[int(act['risk_next24'])]}, mean PM2.5 = {act['pm25_next24_mean']:.1f} ug/m3, "
                   f"max NO2 = {act['no2_next24_max']:.1f} ppb")
    st.subheader("Recommendations (decision support)")
    for r in a["recommendations"]:
        st.markdown(f"- **{r['action']}**  \n  <span class='note'>Reason: {r['reason']} · "
                    f"Source: {r['triggered_by']}</span>", unsafe_allow_html=True)
    st.subheader("Why this decision")
    st.write("Level proposed by each source:", a["sources"])
    for rule in a["rules_applied"]:
        st.markdown(f"- {rule}")
    st.caption("The recommendations are meant for the competent authorities and are never applied automatically.")
