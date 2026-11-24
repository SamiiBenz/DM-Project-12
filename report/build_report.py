"""Builds report/Project12_Report.pdf from models/metrics.json and figures/ (run: python report/build_report.py)"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether)
M = json.load(open(os.path.join(ROOT, "models/metrics.json"))); D = json.load(open(os.path.join(ROOT, "models/dataset.json")))
T, V, AL, AB, TR, N = M["test"], M["validation"], M["alert_test"], M["alert_baseline_persistence"], M["traffic"], M["n_samples"]
fig = lambda n: os.path.join(ROOT, "figures", n)

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceBefore=14, spaceAfter=8, textColor=colors.HexColor("#14233a"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#1f6feb"))
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=10, leading=14.5, alignment=4, spaceAfter=6)
BUL = ParagraphStyle("BUL", parent=P, leftIndent=14, bulletIndent=3, spaceAfter=3, alignment=0)
EQ = ParagraphStyle("EQ", parent=P, alignment=1, fontName="Helvetica-Oblique", spaceBefore=2, spaceAfter=6)
CAP = ParagraphStyle("CAP", parent=P, fontSize=8.5, alignment=1, textColor=colors.HexColor("#667385"))
NOTE = ParagraphStyle("NOTE", parent=P, backColor=colors.HexColor("#fff6dd"), borderColor=colors.HexColor("#e0b84a"), borderWidth=0.6, borderPadding=6, spaceBefore=6, spaceAfter=10)
def p(t): return Paragraph(t, P)
def bl(items): return [Paragraph(t, BUL, bulletText="•") for t in items]
def im(name, w=15.5):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(fig(name)).getSize(); return Image(fig(name), width=w * cm, height=w * cm * ih / iw)
def tab(rows, widths=None, head=True):
    cs = ParagraphStyle("cs", parent=P, fontSize=8.8, leading=11, alignment=1, spaceAfter=0)
    hs = ParagraphStyle("hs", parent=cs, textColor=colors.white, fontName="Helvetica-Bold")
    rows = [[Paragraph(str(c), hs if (head and i == 0) else cs) for c in r] for i, r in enumerate(rows)]
    t = Table(rows, colWidths=widths, hAlign="CENTER")
    st = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d2dd")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14233a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st)); return t
f2 = lambda x: f"{x:.2f}"; f1 = lambda x: f"{x:.1f}"; f3 = lambda x: f"{x:.3f}"

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "Project 12 - Environmental Surveillance & Air Quality"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()

S = []
TH = M["alert_prob_threshold"]; A5 = M["alert_test_at_0.5"]; CC = TR["corr_city"]; PC = D["per_city"]
# ---------------- title page
S += [Spacer(1, 4.5 * cm), Paragraph("Data Mining Project", ParagraphStyle("t0", parent=P, fontSize=13, alignment=1, textColor=colors.HexColor("#667385"))),
      Paragraph("Project 12 - Environmental Surveillance &amp; Air Quality", ParagraphStyle("t1", parent=H1, fontSize=24, alignment=1, leading=30, spaceBefore=10)),
      Paragraph("A multi-agent system that predicts fine-particle pollution peaks and coordinates restriction measures", ParagraphStyle("t2", parent=P, fontSize=13, alignment=1, leading=18)),
      Spacer(1, 1.2 * cm), im("00_architecture.png", 14), Spacer(1, 1.2 * cm),
      Paragraph("<b>Technical report</b><br/>Team: BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane<br/>Submitted to the Professor of the Data Mining module", ParagraphStyle("t3", parent=P, alignment=1, fontSize=12, leading=18)),
      Paragraph("Data Mining module - Project 12", ParagraphStyle("t4", parent=P, alignment=1, textColor=colors.HexColor("#667385"))), PageBreak()]

# ---------------- abstract
S += [Paragraph("Abstract", H1),
 p("Air pollution by fine particles (PM2.5) is a daily public-health problem in large cities. This project builds a <b>multi-agent system</b> with five cooperating agents. "
   "A <b>DataAgent</b> prepares the data, a <b>TrafficAgent</b> uses <b>linear regression</b> to measure the link between traffic and PM2.5, a <b>ForecastAgent</b> uses an <b>LSTM</b> "
   "network to forecast tomorrow's PM2.5 and NO2, an <b>AlertAgent</b> uses <b>logistic regression</b> to estimate the probability of a pollution peak, and a <b>CoordinatorAgent</b> turns these messages into one of four restriction levels. "
   "An interactive web interface lets the user choose a city and a date, override measurements, and watch the agents' decision."),
 p(f"We used the free <b>DEAP</b> dataset: real daily air quality, weather and traffic for {len(D['cities'])} US cities, from {D['date_min']} to {D['date_max']}. On the test period ({N['test']} city-days, {D['test_start']} to {D['date_max']}), "
   f"the LSTM reaches an R<super>2</super> of {f2(T['pm25']['r2'])} for PM2.5 (persistence baseline: {f2(T['persistence_pm25']['r2'])}) and {f2(T['no2']['r2'])} for NO2 (baseline: {f2(T['persistence_no2']['r2'])}). "
   f"The alert model ranks risky days better than the baseline (AUC {f3(AL['auc'])} against {f3(AB['auc'])}) but is <b>not better in F1</b> ({f3(AL['f1'])} against {f3(AB['f1'])})."),
 Paragraph("<b>Note to the Professor.</b> The brief names <i>Air Quality Data in India / US EPA</i> and <i>Urban Traffic Density</i>. We kept the air-quality idea but replaced the traffic file, which describes fictional cities and has no dates, with the free DEAP dataset (real US air quality, weather and traffic); Section 2.1 gives the reasons. Everything can be run from the notebook (Appendix); the interface for your own tests starts at http://127.0.0.1:8050. We have tried to state plainly what the data support and what is only our assumption.", NOTE),
 Paragraph("<b>Main limitations.</b> (1) The data cover only about two years, and the test period (August-December 2020) differs from the training period (wildfire smoke in the west, Covid-19 effects), so results are indicative. "
           f"(2) The traffic regression gives <b>no usable positive effect</b> (coefficient {f1(TR['beta'])}, t = {TR['t_stat']:.1f}); the Coordinator therefore relies on an explicit, adjustable <b>assumption</b> (road traffic causes 20% of PM2.5), not on a measured effect. "
           "(3) PM2.5 values in this file look like US AQI points rather than &micro;g/m<super>3</super>; this is our reading of the data.", NOTE)]

# ---------------- 1 intro
S += [Paragraph("1. Introduction and objectives", H1),
 p("The subject of Project 12 (translated from the French catalogue) is: <i>Environmental Surveillance &amp; Air Quality. Datasets: Air Quality Data in India / US EPA + Urban Traffic Density (Kaggle). "
   "Objective: predict fine-particle pollution peaks and coordinate restriction measures. Techniques: LSTM (time-series forecast of PM2.5/NO2 concentrations), linear regression (correlation with vehicle volume), "
   "logistic regression (health-alert emission). Deliverables: technical report, documented source code, demonstration.</i>"),
 p("We translated this into four concrete goals:")] + bl([
 "forecast tomorrow's PM2.5 and NO2 for each city with an LSTM;",
 "quantify how much traffic volume contributes to PM2.5 with a linear regression;",
 f"estimate the probability of a pollution peak (PM2.5 &ge; {M['alert_threshold']:.0f}, i.e. above the 'Good' band of the US EPA index) with a logistic regression and emit a health alert;",
 "coordinate these results in a multi-agent architecture that recommends restriction measures, and expose it through an interface the teacher can interact with."])

# ---------------- 2 data
srt = sorted(D["cities"], key=lambda c: PC[c]["alert_share"]); show = srt[:3] + srt[14:16] + srt[-3:]
S += [Paragraph("2. Data", H1), Paragraph("2.1 Why the DEAP dataset", H2),
 p("The Kaggle traffic file named in the brief (<i>Urban Traffic Density in Cities</i>) describes fictional cities (drones, flying cars) and has no dates, so it cannot be joined to real pollution days. "
   "The Kaggle India air-quality file has no usable traffic partner either. Public traffic series matching real daily pollution are rare and the multi-city dataset we found on IEEE DataPort is paid, so we looked for a free alternative "
   "and chose <b>DEAP</b> (Bhattacharyya, Nag and Ghosh, <i>Deciphering Environmental Air Pollution with Large Scale City Data</i>, IJCAI 2022; MIT licence; github.com/mayukh18/DEAP). "
   "It combines, for each city and day, pollutants and weather from the Air Quality Open Data Platform (aqicn.org) with the daily vehicle-miles travelled in the city's county (US Bureau of Transportation Statistics). "
   "We therefore use <b>real</b> air, weather and traffic data together, which the brief's original pair of files could not provide."),
 p(f"The raw file has {D['rows_raw']:,} city-days for {D['n_cities_total']} cities. We kept the {len(D['cities'])} cities with at least 600 days having PM2.5, NO2 and traffic ({D['rows_clean']:,} city-days after cleaning). "
   f"Share of missing values in the raw file: PM2.5 {D['missing_pct_raw']['PM2.5']}%, temperature {D['missing_pct_raw']['Temperature']}%, traffic {D['missing_pct_raw']['Traffic']}%, but <b>NO2 {D['missing_pct_raw']['NO2']}%</b>, which is why many cities were dropped."),
 Paragraph("2.2 Limits of the data we identified", H2)] + bl([
 "<b>Units.</b> PM2.5 values are whole numbers with a maximum of 507. This matches US AQI points (aqicn publishes pollutants on the EPA scale), not &micro;g/m<super>3</super>. The documentation does not say so; it is our interpretation, and we use EPA AQI bands for thresholds.",
 "<b>Traffic is county-level.</b> It is the total vehicle-miles of the county, not the traffic at the monitoring station. We convert it to a <b>traffic index</b> = value / median of the city (1.0 = a typical day) so that cities are comparable.",
 "<b>Short period.</b> About two years (2019-01-01 to 2020-12-11): each season is seen at most twice.",
 "<b>Outliers.</b> The raw file contains impossible values (pressure 0, wind speed 119, ozone 500). Values outside plausible physical ranges are set to missing."]) + [
 Paragraph("2.3 Cleaning and features (BENZETTA Sami)", H2)] + bl([
 "daily regular index per city; impossible values set to missing; linear interpolation of gaps of at most 7 days (never extrapolated); rows still incomplete are removed;",
 "features: PM2.5, NO2, traffic index, temperature, humidity, wind speed (daily medians), and sin/cos of the day of the year; standardisation fitted on the training period only;",
 "windows of 14 <b>consecutive</b> days only (windows crossing a data gap are discarded), giving "
 f"{D['windows']:,} samples;",
 f"<b>chronological split</b> 60% / 20% / 20% (train {N['train']:,}, validation {N['val']:,}, test {N['test']:,} samples). Validation starts on {D['val_start']} and the test period on {D['test_start']}. "
 f"The share of peak days is not stable: 10% in training, 7% in validation and 15% in test (summer 2020 wildfire smoke in the western states). The model is thus tested under conditions different from those it learned."]) + [
 tab([["City", "Days kept", "Mean PM2.5", "Days with PM2.5 &ge; 51"]] + [[c.title(), PC[c]["rows"], f1(PC[c]["pm25_mean"]), f"{100 * PC[c]['alert_share']:.0f}%"] for c in show], [4.2 * cm, 2.6 * cm, 3 * cm, 4.2 * cm]),
 Paragraph("Table 1 - Selected cities (three lowest, two middle and three highest alert shares) out of 31; values in AQI points.", CAP),
 im("01_overview.png", 14.5), Paragraph("Figure 1 - 7-day mean PM2.5 (five most polluted cities and mean of all cities) and mean traffic index.", CAP), PageBreak()]

# ---------------- 3 architecture
S += [Paragraph("3. Multi-agent architecture", H1),
 p("Each agent is a Python class with one responsibility and communicates with the others through explicit <i>messages</i> (sender, receiver, kind, content). The messages are logged and displayed in the interface, "
   "which makes the reasoning of the system transparent during the demonstration."),
 tab([["Agent", "Model", "Input", "Output message"],
      ["DataAgent", "cleaning", "DEAP file", "14-day window of features"],
      ["TrafficAgent", "Linear regression", "traffic index, weather, season, city", "traffic effect on PM2.5 (or assumed share)"],
      ["ForecastAgent", "LSTM", "14-day window", "PM2.5 and NO2 forecast for tomorrow"],
      ["AlertAgent", "Logistic regression", "forecasts, today, traffic, weather", f"probability of PM2.5 &ge; {M['alert_threshold']:.0f}"],
      ["CoordinatorAgent", "decision rules", "all messages above", "restriction level + measures"]], [3.3 * cm, 3.5 * cm, 4.5 * cm, 5.2 * cm]),
 Spacer(1, 8), im("00_architecture.png", 13), Paragraph("Figure 2 - Message flow between the agents.", CAP)]

# ---------------- 4 Part A
S += [Paragraph("4. Part A - Linear regression: traffic and PM2.5 (BENZETTA Sami)", H1),
 p("<b>Model.</b> For each city-day, PM2.5 is explained by the traffic index, with weather, seasonal terms and city indicators as control variables:"),
 Paragraph("PM2.5 = b<sub>0</sub> + b<sub>1</sub>&middot;Traffic + b<sub>2</sub>&middot;Temp + b<sub>3</sub>&middot;Humidity + b<sub>4</sub>&middot;Wind + b<sub>5</sub>&middot;sin(doy) + b<sub>6</sub>&middot;cos(doy) + city dummies + error", EQ),
 p("The coefficients are obtained in closed form with the normal equations b = (X<super>T</super>X)<super>-1</super>X<super>T</super>y (implemented in <i>LinearRegressionRidge</i>, with a tiny ridge term for numerical stability). "
   "The controls prevent traffic from receiving an effect that really belongs to the weather, the season or the city. The model is fitted on the training period only."),
 p(f"<b>Results.</b> The traffic coefficient is <b>b<sub>1</sub> = {f2(TR['beta'])} &plusmn; {f2(TR['beta_se'])}</b> AQI points per +1.0 of traffic index (t = {TR['t_stat']:.1f}). "
   f"It is statistically significant but <b>negative</b>: more traffic is associated with <i>less</i> PM2.5, which is not a plausible causal effect. "
   f"The correlation between traffic and PM2.5 is only {f2(TR['corr'])} overall and ranges from {f2(min(CC.values()))} to {f2(max(CC.values()))} between cities. "
   f"The model explains {f2(TR['r2_train'])} of the variance on the training period (mostly through the city, weather and season terms) and only {f2(TR['test']['r2'])} on the test period."),
 p("<b>Interpretation.</b> We do not claim that traffic reduces pollution. Plausible explanations, which we did <u>not</u> test, are: (a) in 2020 traffic dropped during the spring lockdown while smoke from wildfires raised PM2.5 later in the year, "
   "so the two series move in opposite directions for reasons unrelated to each other; (b) county-level vehicle-miles are a rough proxy for the traffic around a monitoring station; (c) PM2.5 is driven mainly by regional sources and weather. "
   "The regression is an association on observational data and cannot separate these cases."),
 p("<b>Consequence for the system.</b> The TrafficAgent uses the regression for what-if estimates only if the coefficient is positive and significant (t &gt; 2). It is not here, so it tells the Coordinator to use an explicit assumption: "
   "road traffic causes 20% of PM2.5, so a traffic cut of x% lowers PM2.5 by 0.20 &times; x% (parameter <i>TRAFFIC_SHARE</i> in <i>src/agents.py</i>, easy to change). With a better traffic series the same code would use the estimated coefficient automatically."),
 im("02_traffic.png", 14.5), Paragraph("Figure 3 - Left: PM2.5 versus traffic index after removing each city's mean (no clear pattern). Right: correlation city by city.", CAP), PageBreak()]

# ---------------- 5 Part B
S += [Paragraph("5. Part B - LSTM forecasting (BOUCHATAL Zakaria)", H1),
 p("<b>Task.</b> Given the last 14 days of [PM2.5, NO2, traffic index, temperature, humidity, wind, sin(doy), cos(doy)], predict PM2.5 and NO2 of the next day. "
   "An LSTM is suited to this task because its memory cell can keep information about the pollution regime of the last days while forgetting what is no longer useful."),
 p("<b>Equations.</b> For each day t, with input x<sub>t</sub>, hidden state h<sub>t-1</sub> and cell state c<sub>t-1</sub>:"),
 Paragraph("i<sub>t</sub> = &sigma;(W<sub>i</sub>x<sub>t</sub> + U<sub>i</sub>h<sub>t-1</sub> + b<sub>i</sub>),&nbsp;&nbsp; f<sub>t</sub> = &sigma;(W<sub>f</sub>x<sub>t</sub> + U<sub>f</sub>h<sub>t-1</sub> + b<sub>f</sub>),&nbsp;&nbsp; o<sub>t</sub> = &sigma;(W<sub>o</sub>x<sub>t</sub> + U<sub>o</sub>h<sub>t-1</sub> + b<sub>o</sub>)", EQ),
 Paragraph("g<sub>t</sub> = tanh(W<sub>g</sub>x<sub>t</sub> + U<sub>g</sub>h<sub>t-1</sub> + b<sub>g</sub>),&nbsp;&nbsp; c<sub>t</sub> = f<sub>t</sub> * c<sub>t-1</sub> + i<sub>t</sub> * g<sub>t</sub>,&nbsp;&nbsp; h<sub>t</sub> = o<sub>t</sub> * tanh(c<sub>t</sub>)", EQ),
 p("The prediction is a dense layer applied to the last hidden state: y = W<sub>y</sub>h<sub>14</sub> + b<sub>y</sub>. The symbol * is the element-wise product and &sigma; the sigmoid."),
 p("<b>Implementation.</b> The libraries scikit-learn, TensorFlow and PyTorch were not available, so the LSTM was written from scratch in NumPy (<i>src/models.py</i>): forward pass, back-propagation through time, Adam optimiser, "
   "gradient clipping (norm 5), early stopping on the validation loss (patience 8) and a forget-gate bias initialised to 1. "
   "The hand-written gradients were checked against finite differences; the maximum relative error is about 7&times;10<super>-8</super>, so the backward pass is correct. "
   "Network: 32 hidden units, batch size 64, learning rate 0.003. One model is shared by all cities."),
 p("<b>Design choice - residual learning.</b> The network predicts the <i>change</i> with respect to today's value rather than the absolute value. "
   "The network starts from the persistence baseline ('tomorrow = today') and learns only a correction. Inputs and targets are standardised using training data only."),
 im("03_lstm_loss.png", 9), Paragraph("Figure 4 - Training and validation loss; training stops when the validation loss stops improving.", CAP),
 Paragraph("Results on the test period", H2),
 tab([["Target", "Model", "MAE", "RMSE", "R2"],
      ["PM2.5", "LSTM", f2(T["pm25"]["mae"]), f2(T["pm25"]["rmse"]), f3(T["pm25"]["r2"])],
      ["PM2.5", "Persistence (today)", f2(T["persistence_pm25"]["mae"]), f2(T["persistence_pm25"]["rmse"]), f3(T["persistence_pm25"]["r2"])],
      ["NO2", "LSTM", f2(T["no2"]["mae"]), f2(T["no2"]["rmse"]), f3(T["no2"]["r2"])],
      ["NO2", "Persistence (today)", f2(T["persistence_no2"]["mae"]), f2(T["persistence_no2"]["rmse"]), f3(T["persistence_no2"]["r2"])]], [2.5 * cm, 4.5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]),
 Spacer(1, 6),
 p(f"The LSTM beats persistence on every metric: PM2.5 MAE {100 * (1 - T['pm25']['mae'] / T['persistence_pm25']['mae']):.0f}% lower and RMSE {100 * (1 - T['pm25']['rmse'] / T['persistence_pm25']['rmse']):.0f}% lower; "
   f"NO2 MAE {100 * (1 - T['no2']['mae'] / T['persistence_no2']['mae']):.0f}% lower. "
   f"Still, an R<super>2</super> of {f2(T['pm25']['r2'])} for PM2.5 means most of the day-to-day variation is not explained; errors are largest during sudden smoke episodes. "
   "The model is also weaker in absolute terms on the test period than on validation (MAE "
   f"{f1(T['pm25']['mae'])} against {f1(V['pm25']['mae'])}), consistent with the shifted conditions."),
 im("04_forecast.png", 14.5), Paragraph("Figure 5 - Forecast versus actual values on test days for the city with the most variable PM2.5.", CAP)]

# ---------------- 6 Part C
S += [Paragraph("6. Part C - Logistic regression, Coordinator and interface (HASSINE Imane)", H1),
 Paragraph("6.1 Health alerts with logistic regression", H2),
 p(f"The AlertAgent estimates P(tomorrow's PM2.5 &ge; {M['alert_threshold']:.0f}) = &sigma;(w<super>T</super>z) with z = [LSTM PM2.5 forecast, LSTM NO2 forecast, today's PM2.5, traffic, temperature, humidity, wind, sin(doy), cos(doy)]. "
   "The model is trained by Newton-Raphson (iteratively reweighted least squares) with L2 regularisation. Using the LSTM forecast as an input is a <i>stacking</i> design: the first agent's output feeds the second agent."),
 p(f"<b>Threshold choice - and a correction.</b> The probability above which an alert is emitted is tuned on the validation set. We first maximised F<sub>2</sub> (recall counted more than precision, since missing a peak is worse than a false alarm). "
   f"On the test period this gave a threshold of 0.09, F1 = 0.447 and 984 false alarms for 465 detected peaks, which we judged unusable. We then switched to maximising F<sub>1</sub> on the validation set, which gives a threshold of {f2(TH)}. "
   "<b>This change was made after seeing the test result</b>, so the reported test figures are slightly optimistic about the procedure. The validation curve itself is flat around its maximum (F1 0.31-0.33 for thresholds 0.15-0.25)."),
 tab([["Test set", "Accuracy", "Precision", "Recall", "F1", "AUC"],
      [f"Logistic, tuned threshold ({f2(TH)})", f3(AL["accuracy"]), f3(AL["precision"]), f3(AL["recall"]), f3(AL["f1"]), f3(AL["auc"])],
      ["Logistic, threshold 0.5", f3(A5["accuracy"]), f3(A5["precision"]), f3(A5["recall"]), f3(A5["f1"]), f3(A5["auc"])],
      [f"Baseline: alert if today &ge; {M['alert_threshold']:.0f}", f3(AB["accuracy"]), f3(AB["precision"]), f3(AB["recall"]), f3(AB["f1"]), f3(AB["auc"])]], [5.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]),
 Spacer(1, 6),
 p(f"<b>Result.</b> In ranking quality the model is clearly better than the naive rule (AUC {f3(AL['auc'])} against {f3(AB['auc'])}). In F1 it is <b>equal, not better</b> ({f3(AL['f1'])} against {f3(AB['f1'])}): "
   f"it detects {AL['tp']} of {AL['tp'] + AL['fn']} real peaks with {AL['fp']} false alarms, while the naive rule detects {AB['tp']} with {AB['fp']} false alarms. "
   "The useful contribution of the model is a graded probability that the Coordinator can use to choose a restriction level, not a better yes/no alert."),
 im("06_alert.png", 14.5), Paragraph("Figure 6 - ROC curve and confusion matrix on the test period.", CAP),
 Paragraph("6.2 Coordinator agent", H2),
 p("The CoordinatorAgent receives the forecast, the alert probability and the traffic effect and selects a level:"),
 tab([["Level", "Name", "Typical measures", "Assumed traffic cut"],
      ["0", "GREEN", "No restriction", "0%"], ["1", "YELLOW", "Health advisory, encourage public transport", "5%"],
      ["2", "ORANGE", "Vehicle restrictions (odd-even scheme, daytime truck ban), dust control", "25%"], ["3", "RED", "Strict vehicle restriction, online classes, industrial curbs", "40%"]],
     [1.5 * cm, 2.2 * cm, 9 * cm, 3.5 * cm]),
 Spacer(1, 6),
 p(f"Rule: if no alert is triggered, level 0. Otherwise the lightest level whose expected effect brings the forecast under {M['alert_threshold']:.0f} is chosen. The effect uses the assumed 20% traffic share (the regression is not usable here). "
   "When even the strongest traffic cut is not enough, the level is escalated according to severity (ORANGE below 101, RED from 101 AQI points, the lower bound of 'Unhealthy for Sensitive Groups'); a forecast of 151 or more ('Unhealthy') with probability of at least 90% is always RED. "
   "The interface states clearly when traffic measures alone are not sufficient. The cut percentages (5/25/40%), the 20% share and the escalation points are <b>our assumptions</b>, not measured policy effects."),
 Paragraph("6.3 Interactive interface", H2),
 p("The interface (<i>src/app.py</i>, standard library only) is a web page served locally at <i>http://127.0.0.1:8050</i>. The user chooses a city and a date of the test period, and may override today's PM2.5, NO2 and traffic index "
   "to simulate scenarios (for example a smoke episode with PM2.5 = 160). The page shows today's values, the LSTM forecast, the alert probability, the colour-coded restriction level with its measures and expected effect, "
   "a chart of the last 30 days with the forecast and the real next-day value, and the messages exchanged by the agents. It is launched from the last cells of the notebook or with <i>python run_app.py</i>.")]

# ---------------- 7 testing
S += [Paragraph("7. Verification", H1)] + bl([
 "LSTM gradients checked against finite differences (relative error about 7&times;10<super>-8</super>);",
 "linear regression checked on simulated data with known coefficients (recovered exactly); logistic regression run on simulated data (AUC 0.89 on a case with moderate signal);",
 "chronological split: no information from the future is used for training, scaling or threshold choice (see the correction in Section 6.1);",
 "the notebook was executed from the first to the last cell without error; the interface API was queried for several cities and dates, including a manual override and an invalid date (clean error message);",
 "the interface server was tested through its API and the JavaScript of the page was syntax-checked."])

# ---------------- 8 discussion
S += [Paragraph("8. Discussion, limits and improvements", H1)] + bl([
 "<b>Short, shifting data.</b> Two years only, and a test period (Aug-Dec 2020) with wildfire smoke and Covid-19 effects. Results on it are indicative, not a guarantee for other periods or cities.",
 "<b>Traffic effect not identified.</b> The regression gives a negative coefficient that we do not interpret causally. The Coordinator's what-if estimates rest on an assumption (20% traffic share). Station-level traffic, a longer period and a model of the lockdown would be needed.",
 "<b>LSTM.</b> It improves on persistence, but explains only about 30% of the variance of PM2.5 on the test period.",
 "<b>Alerts.</b> Equal to the naive rule in F1; better in AUC. Peaks are rare (7-15% of days) and city-specific (Los Angeles: 45% of days at or above 51, Tucson: 1%), so one global model serves very different cities.",
 "<b>Units.</b> PM2.5 is in AQI points by our interpretation; NO2 has 34% missing values in the raw file.",
 "<b>Possible improvements:</b> several years of data; weather forecasts as inputs; one model per city or city embeddings; a multi-day horizon; comparison with a GRU or Transformer; calibrated probabilities; cost-based choice of the alert threshold with health experts."])
S += [Paragraph("9. Conclusion", H1),
 p("We built a complete multi-agent system around the three required techniques - LSTM, linear regression and logistic regression - from data cleaning to an interactive decision interface, using a free dataset that combines real air, weather and traffic data. "
   "The LSTM improves on the persistence baseline; the alert probability ranks days better than the baseline but does not beat it in F1; and the traffic effect could not be established from these data. "
   "The system turns a forecast into an explainable restriction recommendation and states what is estimated, what is assumed and what remains to be validated.")]

# ---------------- 10 work split
S += [Paragraph("10. Work distribution", H1),
 tab([["Member", "Responsibility", "Main files", "Report sections"],
      ["BENZETTA Sami", "Dataset search and choice, data cleaning, exploratory analysis, linear regression (TrafficAgent), figures 1 and 3", "src/data.py, LinearRegressionRidge (models.py), TrafficAgent, DataAgent", "2, 4"],
      ["BOUCHATAL Zakaria", "Windowing, LSTM implementation and gradient check, training, evaluation against baseline (ForecastAgent)", "LSTM class (models.py), ForecastAgent, train.py", "5"],
      ["HASSINE Imane", "Logistic regression, threshold tuning, Coordinator rules, web interface, notebook assembly, integration", "LogisticRegression (models.py), AlertAgent, CoordinatorAgent, src/app.py, run_app.py", "3, 6"],
      ["All", "Introduction, discussion, conclusion, presentation", "report, slides", "1, 7, 8, 9"]], [2.8 * cm, 5.9 * cm, 5.3 * cm, 2.6 * cm]),
 Spacer(1, 8),
 Paragraph("Appendix - How to run", H2)] + bl([
 "Open <i>Project12_Air_Quality.ipynb</i> in Jupyter (Anaconda) and choose Restart &amp; Run All; the last cells start the interface.",
 "Or from a terminal in the project folder: <i>python run_app.py</i> (interface), <i>python train.py</i> (retrain, print metrics, redraw figures).",
 "Requirements: Python 3, numpy, pandas, matplotlib (all included in Anaconda). No deep-learning library is needed.",
 "Data file: <i>data/deap-us-cities/city_pollution_data.csv</i> (DEAP, MIT licence). Then <i>python report/build_report.py</i> and <i>python presentation/build_pptx.py</i> refresh this report and the slides."])

doc = SimpleDocTemplate(os.path.join(ROOT, "report", "Project12_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="Project 12 - Environmental Surveillance & Air Quality", author="BENZETTA Sami, BOUCHATAL Zakaria, HASSINE Imane")
doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("report written")
