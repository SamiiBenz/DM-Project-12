# Project 12 - Environmental Surveillance & Air Quality

A multi-agent system that **forecasts fine-particle (PM2.5) and NO2 pollution** with an **LSTM**, measures the
**link between road traffic and pollution** with a **linear regression**, and issues **health alerts** for the next
24 hours with a **logistic regression**. A coordinator agent combines the three results and proposes
**restriction measures** as decision support.

> The data are **historical** (2013-2018 for Minneapolis, 2015-2020 for Delhi): this is not a real-time system.
> Alerts are informative and are not a medical diagnosis. Recommendations are proposals for the competent
> authorities; nothing is applied automatically.

**Team:** BENZETTA Sami · BOUCHATAL Zakaria · HASSINE Imane

## 1. How to run the project

The repository contains the code, the trained models and the data needed for the demonstration
(EPA, UCI traffic and prepared Delhi data). Nothing needs to be downloaded or trained.

**Step 1 - Python.** Install Python 3.10, 3.11 or 3.12 (64-bit), or Anaconda.

**Step 2 - Get the project.** Download it from GitHub (*Code > Download ZIP*, then unzip) or run
`git clone https://github.com/SamiiBenz/DM-Project-12.git`.

**Step 3 - Install the libraries** in a terminal opened in the project folder:

```powershell
# with Anaconda (Anaconda Prompt)
conda create -n project12 python=3.11 -y
conda activate project12
pip install -r requirements.txt

# or with plain Python
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Step 4 - Run it**, in the same terminal and folder:

```powershell
streamlit run dashboard/app.py      # interactive dashboard, opens http://localhost:8501
python -m pytest tests/ -q          # automated tests: 30 passed, 1 skipped
python main.py demo                 # the six agents on 10 situations, in the terminal
```

Or open `Project12_Notebook.ipynb` in Jupyter (`pip install notebook`, then `jupyter notebook`) and choose
*Run All*: it shows all results, runs the tests and the agents, and starts the dashboard.

The versions in `requirements.txt` are the ones used to train the models: other versions of TensorFlow or
scikit-learn may fail to load the saved models (in that case run `python main.py train`).

**Optional - the two large Kaggle files** (`city_hour.csv`, 63 MB, and `futuristic_city_traffic.csv`, 96 MB) are
not in the repository. They are only needed to redo the exploratory analysis (`python main.py eda`) and for the
one skipped test. Download them from Kaggle (*Air Quality Data in India* and *Urban Traffic Density in Cities*)
into `data/raw/`.

### Suggested demonstration (dashboard, about 8 minutes)

| Step | Dashboard page | What to show |
|---|---|---|
| 1 | 1. Overview | The datasets, key figures and the six agents |
| 2 | 2. Monitoring | PM2.5 and NO2 history with the EPA and WHO thresholds |
| 3 | 3. LSTM forecast | Next-hour and next-24-hour forecasts against measurements and baselines, Delhi experiment |
| 4 | 4. Traffic analysis | Coefficients and p-values of the linear regression |
| 5 | 5. Risk classification | Alert results, confusion matrices, Delhi alert experiment |
| 6 | 6. Agents | Hour `2018-01-05 02:00`, scenario *None* -> **Run a cycle**: the 7 messages and each agent's output |
| 7 | 7. Recommendations | Final level (High, alert issued), recommendations, rules applied, what really happened |
| 8 | 6 then 7 | **Simulated** scenario *NO2 raised by 45 ppb* at `2018-03-06 08:00` -> traffic recommendation (rule R3) |

Direct link: `http://localhost:8501/?page=7&scenario=no2_+45&time=2018-03-06%2008:00`

### Terminal demonstration

```powershell
python main.py demo                                   # 10 cycles, summary in reports/demo_scenarios.json
python main.py run --time "2018-01-05 02:00" --scenario historical
```

Simulated scenarios: `historical`, `traffic_+30%`, `traffic_-30%`, `pm25_+15`, `no2_+45`, `severe_episode`.

## 2. Datasets

| Dataset | Use in the project |
|---|---|
| **US EPA Air Quality** (AQS hourly files 88101 and 42602) | PM2.5 and NO2 of the station *Minneapolis Near Road I-35/I-94* (27-053-0962): main data of the agents |
| **UCI Metro Interstate Traffic Volume** (CC BY 4.0) | Real hourly traffic on the I-94, on the same corridor as the EPA station: used for the traffic regression |
| **Air Quality Data in India** (Kaggle, CC0) | Hourly PM2.5 and NO2 of **Delhi**: second LSTM experiment and alert experiment |
| **Urban Traffic Density** (Kaggle) | Reviewed: six **fictional** cities (MetropolisX, ...) and **no dates**, so it cannot be aligned with real pollution data |

The EPA, UCI and prepared Delhi files are included. To download everything again from the official sources (10 to 30 minutes): `python main.py download`.

## 3. Organisation

| Member | Part | Folders |
|---|---|---|
| BENZETTA Sami | Data collection and preparation, linear regression (traffic and pollution), data and traffic agents | `common/` (loading, cleaning, dataset, eda, download), `linear_regression/` |
| BOUCHATAL Zakaria | Evaluation protocol (chronological split, metrics, baselines), LSTM forecasting, prediction agent | `lstm/`, `common/split.py`, `common/metrics.py` |
| HASSINE Imane | Logistic regression (risk classes and alerts), risk and coordination agents, decision rules, scenarios, dashboard | `logistic_regression/`, `multi_agent/rules.py`, `multi_agent/scenarios.py`, `dashboard/` |
| All three | Message bus, base agent, assembly of the system, tests, report and presentation | `multi_agent/`, `tests/`, `main.py` |

```
config.py              shared constants (paths, EPA/WHO/Indian thresholds, hyperparameters)
main.py                download | eda | train-lstm | train-linear | train-logistic | train | demo | run
common/                data loading, cleaning, unified dataset, chronological split, metrics, exploratory analysis
lstm/                  time series, LSTM and SimpleRNN, training and evaluation (Minneapolis and Delhi)
linear_regression/     traffic preparation, OLS with HAC errors, review of Urban Traffic Density
logistic_regression/   risk categories, multinomial logistic regression, alert threshold, Delhi alert
multi_agent/           messages and bus, base agent, 6 agents, decision rules R1-R4, scenarios, system
dashboard/app.py       Streamlit demonstration (7 pages)
tests/                 31 automated tests
data/ saved_models/ reports/   data, trained models, metrics and figures
```

## 4. Multi-agent architecture

```
START -> [1 Collection] -> DATA_READY -> [2 Processing] -> FEATURES_READY -+-> [3 Forecast, LSTM] --- FORECAST ---+
                                                                          +-> [4 Traffic, linear regression]       |
                                                                          +-> [5 Risk, logistic regression] <------+
[3] FORECAST + [4] TRAFFIC_IMPACT + [5] RISK_ASSESSMENT -> [6 Coordination] -> ASSESSMENT -> dashboard
```

- Agents never call each other: they publish typed messages on a bus.
- Agent 5 waits for the LSTM forecast, which is one of its inputs.
- The coordinator applies four rules: **R1 precaution** (most severe level), **R2 confidence** (agreement between
  sources), **R3 traffic** (a traffic restriction is only proposed if the traffic effect on the pollutant responsible
  is significant), **R4 anticipation** (forecast peaks).
- If an agent fails, it publishes an `ERROR` message and the coordinator produces a partial assessment.

## 5. Reproducing the results

```powershell
python main.py eda             # exploratory analysis (about 20 s)
python main.py train-lstm      # 2 Minneapolis LSTMs + Delhi LSTM (about 6 min on a CPU)
python main.py train-linear    # linear regression (about 10 s)
python main.py train-logistic  # logistic regression (uses the LSTM forecasts)
python main.py demo            # cycles of the agents
python -m pytest tests/ -v     # 31 tests (30 + 1 skipped without the Kaggle files)
```

Training is deterministic (seed 42). Metrics are written to `reports/metrics.json`, figures to `reports/figures/`.

## 6. Results (chronological test set: 31 Dec 2017 - 30 Sep 2018)

| Model | Result | Baseline |
|---|---|---|
| LSTM, PM2.5 next hour | RMSE 4.15 ug/m3, R2 0.62 | persistence RMSE 4.61, R2 0.54 |
| LSTM, NO2 next hour | RMSE 3.37 ppb, R2 0.88 | persistence RMSE 3.70, R2 0.85 |
| LSTM, mean PM2.5 of the next 24 h | RMSE 3.44 ug/m3, R2 0.41 | last 24 h: RMSE 4.06, R2 0.17 |
| LSTM, max NO2 of the next 24 h | RMSE 8.99 ppb, R2 0.40 | last 24 h: RMSE 11.46, R2 0.03 |
| LSTM Delhi, PM2.5 next hour | RMSE 14.4 ug/m3 | persistence RMSE 15.4 |
| Linear regression NO2 ~ traffic + weather | +0.75 ppb per 1,000 vehicles/h, p = 3e-48 | - |
| Linear regression PM2.5 ~ traffic + weather | not significant (p = 0.38) | - |
| Logistic regression, risk of the next 24 h | macro F1 0.557; alert catches 86 % of 'High' hours, but only 15 % of alerts are right | persistence: macro F1 0.487, 15 % of 'High' hours caught |
| Logistic regression Delhi, 'Poor' next 24 h | F1 0.898, AUC 0.975 | persistence F1 0.899 |

Honest reading: the LSTMs beat the naive forecasts, clearly for the next 24 hours; traffic has a clear effect on NO2
but not on PM2.5; the next-24-hour alert finds most high-risk periods but with many false alarms, and adding the LSTM
forecast to the logistic regression improves it only slightly (macro F1 0.557 against 0.552 without it).

## 7. Common problems

| Error | Solution |
|---|---|
| `python` is not recognised | Reinstall Python and tick "Add to PATH" |
| `activate` is blocked in PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| TensorFlow does not install | Use Python 3.10, 3.11 or 3.12, 64-bit |
| Error when loading a saved model | Install the exact versions of `requirements.txt`, or retrain: `python main.py train` |
| `FileNotFoundError data/raw/...` | `python main.py download` |
| "Incomplete window" (ERROR) | The chosen hour falls in a data gap: choose another hour, preferably in 2018 |
| Port 8501 already used | `streamlit run dashboard/app.py --server.port 8502` |

## 8. Sources and licences

- US EPA AirData, Pre-Generated Data Files - https://aqs.epa.gov/aqsweb/airdata/download_files.html (public domain)
- Hogue, J. (2019). *Metro Interstate Traffic Volume*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B (CC BY 4.0)
- *Air Quality Data in India (2015-2020)*, Kaggle, CPCB data (CC0)
- *Urban Traffic Density in Cities*, Kaggle (MIT)
