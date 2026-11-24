"""Builds presentation/Project12_Presentation.pptx from models/metrics.json and figures/  (python presentation/build_pptx.py)"""
import json, os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(open(os.path.join(ROOT, "models/dataset.json"))); M = json.load(open(os.path.join(ROOT, "models/metrics.json"))); T, AL, AB, TR, N = M["test"], M["alert_test"], M["alert_baseline_persistence"], M["traffic"], M["n_samples"]; CC = TR["corr_city"]
fig = lambda n: os.path.join(ROOT, "figures", n)
NAVY, BLUE, GREY, LIGHT = RGBColor(0x14, 0x23, 0x3A), RGBColor(0x1F, 0x6F, 0xEB), RGBColor(0x66, 0x73, 0x85), RGBColor(0xF1, 0xF5, 0xFA)
LV = [RGBColor(0x2E, 0x9E, 0x5B), RGBColor(0xC9, 0xA4, 0x00), RGBColor(0xE0, 0x7B, 0x00), RGBColor(0xC6, 0x28, 0x28)]
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5); BL = prs.slide_layouts[6]

def tb(s, x, y, w, h, text, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, l in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        r = p.add_run(); r.text = l; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return b
def bullets(s, x, y, w, h, items, size=20, gap=8):
    b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = b.text_frame; tf.word_wrap = True
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        r = p.add_run(); r.text = "•  " + t; r.font.size = Pt(size); r.font.color.rgb = NAVY; r.font.name = "Calibri"
    return b
def rect(s, x, y, w, h, fill, line=None):
    r = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); r.fill.solid(); r.fill.fore_color.rgb = fill
    if line: r.line.color.rgb = line
    else: r.line.fill.background()
    r.adjustments[0] = 0.06; r.shadow.inherit = False; return r
def slide(title, who=None, notes=""):
    s = prs.slides.add_slide(BL); band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.05)); band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
    tb(s, 0.5, 0.18, 10.2, 0.7, title, 28, True, RGBColor(255, 255, 255), anchor=MSO_ANCHOR.MIDDLE)
    if who: 
        r = rect(s, 10.9, 0.27, 2.0, 0.5, BLUE); tf = r.text_frame; tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        ru = tf.paragraphs[0].add_run(); ru.text = who; ru.font.size = Pt(14); ru.font.bold = True; ru.font.color.rgb = RGBColor(255, 255, 255)
    return s
def pic(s, name, x, y, w=None, h=None):
    kw = {}; 
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(fig(name), Inches(x), Inches(y), **kw)
def kpi(s, x, y, w, big, small, color=BLUE):
    rect(s, x, y, w, 1.55, LIGHT); tb(s, x, y + 0.12, w, 0.8, big, 34, True, color, PP_ALIGN.CENTER); tb(s, x + 0.1, y + 0.95, w - 0.2, 0.6, small, 14, False, GREY, PP_ALIGN.CENTER)
def table(s, x, y, w, rows, colw, size=15, rh=0.45):
    gt = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rh * len(rows))).table
    for j, cw in enumerate(colw): gt.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = gt.cell(i, j); c.text = str(v); p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            p.runs[0].font.size = Pt(size); p.runs[0].font.name = "Calibri"; p.runs[0].font.bold = (i == 0)
            p.runs[0].font.color.rgb = RGBColor(255, 255, 255) if i == 0 else NAVY
            c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else RGBColor(255, 255, 255))
    return gt
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"

# 1 title
s = prs.slides.add_slide(BL); bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb(s, 0.8, 1.7, 11.7, 0.6, "DATA MINING PROJECT  -  PROJECT 12", 18, True, RGBColor(0x8F, 0xB8, 0xFF))
tb(s, 0.8, 2.3, 11.7, 1.8, "Environmental Surveillance & Air Quality", 48, True, RGBColor(255, 255, 255))
tb(s, 0.8, 3.9, 11.7, 1, "A multi-agent system that predicts fine-particle pollution peaks and coordinates restriction measures", 24, False, RGBColor(0xDD, 0xE6, 0xF3))
tb(s, 0.8, 5.6, 11.7, 0.5, "BENZETTA Sami  -  BOUCHATAL Zakaria  -  HASSINE Imane", 18, False, RGBColor(0xAA, 0xB7, 0xC9))

# 2 problem
s = slide("The problem and our objective", None, "All. Explain why PM2.5 matters (health), and what the teacher asked: LSTM, linear regression, logistic regression inside a multi-agent system, with an interface.")
bullets(s, 0.6, 1.4, 6.3, 5, ["Fine particles (PM2.5) cause respiratory and cardiovascular disease; peaks need anticipation, not reaction.",
        "Goal: predict tomorrow's pollution, estimate the risk of a peak, and recommend restriction measures.",
        "Imposed techniques: LSTM, linear regression, logistic regression, in a multi-agent architecture.",
        "Deliverables: report, documented code, demonstration with an interface."], 20)
rect(s, 7.3, 1.5, 5.4, 4.9, LIGHT); tb(s, 7.5, 1.6, 5, 0.5, "What the system answers", 20, True, BLUE)
bullets(s, 7.5, 2.2, 5, 4, ["How polluted will tomorrow be?  (LSTM)", "How much does traffic contribute?  (linear regression)", "Is a pollution peak likely?  (logistic regression)", "Which restriction level should we apply?  (Coordinator)"], 18)

# 3 data
s = slide("Data: DEAP (free, real)", "BENZETTA", "BENZETTA. Explain why we changed datasets: the Kaggle traffic file in the brief is fictional and undated, and the multi-city dataset on IEEE DataPort is paid. DEAP is free and has real air quality, weather and traffic together. Be upfront about the units (AQI points, our reading) and the short period.")
bullets(s, 0.6, 1.4, 7.4, 5.4, [f"DEAP (IJCAI 2022, MIT licence): daily air quality, weather and county vehicle-miles for US cities, {D['date_min']} to {D['date_max']}.",
        f"{D['n_cities_total']} cities in the file; {len(D['cities'])} kept (>= 600 days with PM2.5, NO2 and traffic): {D['rows_clean']:,} city-days.",
        "Features: PM2.5, NO2, traffic index, temperature, humidity, wind, season.",
        "Cleaning: impossible values removed, gaps <= 7 days interpolated, 14 consecutive days per window.",
        f"Chronological split 60/20/20 (train {N['train']:,}, val {N['val']:,}, test {N['test']:,}); test = {D['test_start']} to {D['date_max']}."], 18, 9)
rect(s, 8.3, 1.5, 4.6, 4.6, RGBColor(0xFF, 0xF6, 0xDD), RGBColor(0xE0, 0xB8, 0x4A)); tb(s, 8.5, 1.6, 4.2, 0.5, "Limits we found", 18, True, RGBColor(0x9A, 0x6B, 0x00))
tb(s, 8.5, 2.15, 4.2, 3.9, ["PM2.5 looks like US AQI points, not ug/m3 (our reading).", "Traffic is county-level, not at the sensor.", "Only ~2 years: seasons seen at most twice.", "Test period has wildfire smoke: 15% peak days vs 7% in validation."], 15, False)

# 4 architecture
s = slide("Multi-agent architecture", None, "HASSINE presents. Each agent has one job; they exchange logged messages, shown in the interface.")
pic(s, "00_architecture.png", 0.6, 1.3, w=8.3)
bullets(s, 9.1, 1.5, 3.9, 5, ["Agents talk through explicit, logged messages.", "Forecast feeds the Alert agent (stacking).", "Traffic agent tells the Coordinator what a traffic cut is worth.", "Coordinator chooses one of 4 levels."], 17)

# 5 part A overview
s = slide("Part A - Data exploration", "BENZETTA", "BENZETTA. Show the overview: PM2.5 spikes in September 2020 (western wildfires) dominate the top panel; traffic index drops in spring 2020.")
pic(s, "01_overview.png", 0.5, 1.3, w=7.9)
bullets(s, 8.7, 1.5, 4.3, 5, ["Top: PM2.5 of the five most polluted cities and the mean of all cities (7-day mean).", "Big spike in autumn 2020: western wildfire smoke.", "Bottom: mean traffic index; it drops in spring 2020 (lockdowns).", f"Peak days (PM2.5 >= {M['alert_threshold']:.0f}): {100 * D['alert_share_overall']:.0f}% of all city-days."], 16)

# 6 part A regression
s = slide("Part A - Linear regression: traffic vs PM2.5", "BENZETTA", "BENZETTA. Key message: the effect is significant but NEGATIVE, which we do not interpret causally. Possible reasons (untested): lockdown traffic drop coinciding with later wildfire smoke, county-level traffic, regional sources. The Coordinator therefore uses an explicit assumption (20% traffic share).")
kpi(s, 0.6, 1.4, 3.8, f"b1 = {f2(TR['beta'])}", f"AQI points per +1.0 traffic index, t = {TR['t_stat']:.1f}: negative", RGBColor(0xC6, 0x28, 0x28)); kpi(s, 4.6, 1.4, 3.8, f2(TR["corr"]), f"overall correlation; per city {f2(min(CC.values()))} to {f2(max(CC.values()))}")
kpi(s, 8.6, 1.4, 4.1, f"R2 = {f2(TR['test']['r2'])}", "on the test period (explanatory model only)", GREY)
pic(s, "02_traffic.png", 0.6, 3.4, w=6.5)
bullets(s, 7.3, 3.4, 5.7, 3.5, ["PM2.5 = b0 + b1*traffic + weather + season + city", "Closed-form least squares", "A negative effect is not plausible as a cause: we do not use it", "Coordinator falls back on an ASSUMPTION: traffic = 20% of PM2.5 (adjustable)"], 16, 5)

# 7 LSTM design
s = slide("Part B - LSTM forecasting: design", "BOUCHATAL", "BOUCHATAL. Explain gates in one sentence each. Mention that sklearn/torch were not available so the LSTM was coded in NumPy, with a gradient check. Explain residual learning.")
bullets(s, 0.6, 1.4, 6.6, 5.5, ["Input: last 14 days of PM2.5, NO2, traffic, temperature, humidity, wind, season", "Output: PM2.5 and NO2 of tomorrow", "1 LSTM layer, 32 units, Adam, gradient clipping, early stopping; one model for all cities", "Written from scratch in NumPy (no ML library available)", "Gradient check vs finite differences: error ~7e-8", "Residual learning: the net predicts the change from today, so it starts from the 'tomorrow = today' baseline"], 18, 9)
rect(s, 7.6, 1.5, 5.2, 4.9, LIGHT); tb(s, 7.8, 1.6, 4.8, 0.5, "LSTM cell", 20, True, BLUE)
tb(s, 7.8, 2.2, 4.8, 4, ["forget gate   f = sigmoid(Wf x + Uf h + bf)", "input gate    i = sigmoid(Wi x + Ui h + bi)", "candidate     g = tanh(Wg x + Ug h + bg)", "cell state    c = f * c_prev + i * g", "output gate   o = sigmoid(Wo x + Uo h + bo)", "hidden        h = o * tanh(c)"], 15)

# 8 LSTM results
s = slide("Part B - LSTM results (test period)", "BOUCHATAL", "BOUCHATAL. The LSTM beats persistence on every metric. Still only about 30% of the variance of PM2.5 is explained, and extreme smoke episodes are underestimated (for example Portland on 12 Sept 2020: forecast 169, actual 404).")
pic(s, "04_forecast.png", 0.4, 1.25, w=7.4)
table(s, 8.0, 1.5, 5.0, [[" ", "MAE", "R2"], ["PM2.5 LSTM", f2(T["pm25"]["mae"]), f2(T["pm25"]["r2"])], ["PM2.5 today=tomorrow", f2(T["persistence_pm25"]["mae"]), f2(T["persistence_pm25"]["r2"])],
        ["NO2 LSTM", f2(T["no2"]["mae"]), f2(T["no2"]["r2"])], ["NO2 today=tomorrow", f2(T["persistence_no2"]["mae"]), f2(T["persistence_no2"]["r2"])]], [2.7, 1.15, 1.15], 14)
bullets(s, 8.0, 4.1, 5.0, 3, [f"PM2.5 MAE {100 * (1 - T['pm25']['mae'] / T['persistence_pm25']['mae']):.0f}% and RMSE {100 * (1 - T['pm25']['rmse'] / T['persistence_pm25']['rmse']):.0f}% lower than persistence", f"NO2 MAE {100 * (1 - T['no2']['mae'] / T['persistence_no2']['mae']):.0f}% lower", "Largest errors during sudden smoke episodes"], 16, 6)

# 9 logistic
s = slide("Part C - Health alert with logistic regression", "HASSINE", "HASSINE. Be upfront: AUC is better than the naive rule, F1 is the same (0.555 vs 0.558). We first tuned for F2, got too many false alarms on the test period, and switched to F1 on validation: a choice made after seeing the test result.")
pic(s, "06_alert.png", 0.4, 1.3, w=7.6)
kpi(s, 8.3, 1.4, 2.2, f3(AL["auc"]), "AUC (baseline " + f2(AB["auc"]) + ")"); kpi(s, 10.7, 1.4, 2.2, f2(AL["f1"]), "F1 (baseline " + f2(AB["f1"]) + ")", GREY)
bullets(s, 8.3, 3.2, 4.7, 3.5, [f"Alert = PM2.5 >= {M['alert_threshold']:.0f} AQI points tomorrow", "Inputs: LSTM forecasts, today, traffic, weather, season", f"Threshold {f2(M['alert_prob_threshold'])}, tuned on validation (F1)", f"{AL['tp']} of {AL['tp'] + AL['fn']} peaks caught, {AL['fp']} false alarms", "Value: a graded probability, not a better yes/no"], 15, 5)

# 10 coordinator
s = slide("Part C - Coordinator: restriction levels", "HASSINE", "HASSINE. The Coordinator chooses the lightest level expected to bring PM2.5 under 51, using the assumed 20% traffic share. Cuts per level and escalation points are our assumptions, not measured effects.")
names = [("0  GREEN", "No restriction", "0%"), ("1  YELLOW", "Health advisory, public transport", "5%"), ("2  ORANGE", "Odd-even scheme, truck ban, dust control", "25%"), ("3  RED", "Strict restriction, online classes, industrial curbs", "40%")]
for i, (a, b, c) in enumerate(names):
    y = 1.4 + i * 1.05; r = rect(s, 0.6, y, 2.6, 0.85, LV[i]); tb(s, 0.6, y, 2.6, 0.85, a, 20, True, RGBColor(255, 255, 255), PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    tb(s, 3.4, y, 5.2, 0.85, b, 17, False, NAVY, anchor=MSO_ANCHOR.MIDDLE); tb(s, 8.4, y, 1.6, 0.85, "traffic -" + c, 15, False, GREY, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 0.6, 5.7, 12, 1.5, ["Expected PM2.5 drop = assumed 20% traffic share x traffic cut. If traffic cuts alone cannot suffice, the level escalates with severity (ORANGE below 101, RED from 101 AQI points).", "The interface says explicitly when measures alone are NOT sufficient."], 16, 4)

# 11 demo
s = slide("Live demonstration - the interface", "HASSINE", "HASSINE. Launch from the notebook (last cells) or run_app.py. Scenarios (real outputs): Tucson 2020-10-15 -> GREEN, forecast 32, actual 38. Los Angeles 2020-09-10 -> YELLOW, forecast 46, actual 40. Seattle 2020-09-14 -> RED, forecast 167, actual 212. Portland 2020-09-12 -> RED, forecast 169 but actual 404: the model underestimates the extreme. Tucson 2020-10-15 + PM2.5 override 160 -> RED.")
steps = ["Open the notebook, run the last cells (or: python run_app.py)", "Browser opens http://127.0.0.1:8050", "Choose a city and a date from the test period", "Optional: override today's PM2.5 / NO2 / traffic to simulate a smoke episode", "Read: forecast, alert probability, restriction level, agents' messages"]
for i, t in enumerate(steps):
    y = 1.4 + i * 0.95; c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), Inches(y), Inches(0.6), Inches(0.6)); c.fill.solid(); c.fill.fore_color.rgb = BLUE; c.line.fill.background()
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER; r = c.text_frame.paragraphs[0].add_run(); r.text = str(i + 1); r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
    tb(s, 1.6, y - 0.02, 7.2, 0.7, t, 18, anchor=MSO_ANCHOR.MIDDLE)
rect(s, 9.0, 1.4, 4.0, 4.9, LIGHT); tb(s, 9.2, 1.5, 3.6, 4.7, ["Example cases", "Tucson, 15 Oct 2020 -> GREEN", "Los Angeles, 10 Sep 2020 -> YELLOW", "Seattle, 14 Sep 2020 -> RED", "Tucson + PM2.5 override 160 -> RED", "Portland, 12 Sep 2020: RED, but the extreme is underestimated (forecast 169, actual 404)"], 16, False)

# 12 limits
s = slide("Limits and next steps", None, "All. Be upfront about each limit; the report has the numbers.")
bullets(s, 0.6, 1.4, 6.3, 5.6, ["Only ~2 years of data; the test period (Aug-Dec 2020) has wildfire smoke: results are indicative", "Traffic effect not identified (negative coefficient); the 20% traffic share and the cuts per level are assumptions", "LSTM beats persistence but explains ~30% of PM2.5 variance; extremes underestimated", "Alert model: better AUC, same F1 as 'today >= 51'", "Units are our interpretation (AQI points); NO2 has 34% missing values"], 18, 10)
rect(s, 7.2, 1.5, 5.7, 4.6, LIGHT); tb(s, 7.4, 1.6, 5.3, 0.5, "Next steps", 20, True, BLUE)
bullets(s, 7.4, 2.2, 5.3, 4, ["Several years of data, station-level traffic", "Weather forecasts as inputs", "Multi-day horizon; one model per city", "GRU / Transformer comparison; calibrated alert probabilities"], 18, 9)

# 13 split + Q&A
s = slide("Who did what", None, "All. Close with the work split, then take questions. Each student answers questions about his part.")
table(s, 0.6, 1.5, 12.1, [["Student", "Part", "Contribution"], ["BENZETTA Sami", "Data + linear regression", "Dataset choice, cleaning, EDA, TrafficAgent, traffic effect"], ["BOUCHATAL Zakaria", "LSTM", "From-scratch LSTM, gradient check, training, evaluation"],
        ["HASSINE Imane", "Alerts + Coordinator + interface", "Logistic regression, restriction levels, web interface, integration"]], [3.0, 3.9, 5.2], 17, 0.7)
tb(s, 0.6, 5.2, 12.1, 1, "Thank you, Professor - your questions?", 36, True, BLUE, PP_ALIGN.CENTER)
prs.save(os.path.join(ROOT, "presentation", "Project12_Presentation.pptx")); print("pptx written")
