# Project 12 – Environmental Monitoring & Air Quality (Multi-Agent System)

Data Mining project – 4th year engineering.
Team: **BENZETTA Sami · BOUCHATAL Zakaria · HASSINE Imane**

Goal: forecast fine-particle pollution peaks (PM2.5 / NO2) and coordinate traffic-restriction measures, using a multi-agent architecture:

| Agent | Model | Job |
|---|---|---|
| Forecasting Agent | **LSTM** (PyTorch) | 14 days of pollutants → PM2.5 and NO2 for the next 3 days |
| Traffic Correlation Agent | **Linear Regression** (×2) | traffic density model + PM2.5 ↔ traffic NOx link → effect of each restriction |
| Health Alert Agent | **Logistic Regression** | P(tomorrow's AQI is "Poor" or worse) → alert level 0–3 |
| Coordinator Agent | rules | picks the lightest restriction that brings PM2.5 ≤ 90 µg/m³ |

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py          # opens the interface in the browser
```
On Windows you can also double-click `run_app.bat`.

The trained models are already in `models/`, so the interface works even without the `data/` folder.

## Demo notebook

`Project12_Demo.ipynb` walks through the whole project: the two datasets, each agent with its results,
the full multi-agent pipeline on real cases, the automatic tests, and at the end it launches the interface.
It is saved with its outputs, so it can be read directly on GitHub. To run it, open it in Jupyter
(e.g. Anaconda) from the project folder and choose *Run All*.

## Data

Both datasets come from **Kaggle**. GitHub refuses files larger than 100 MiB (and the website upload accepts only 25 MiB per file), so the `data/` folder of this repository does **not** contain the complete datasets. It only contains the two files the project uses, one of them compressed:

| Dataset (Kaggle) | File | Rows | In this repository? |
|---|---|---|---|
| Air Quality Data in India (2015–2020) | `city_day.csv` | 29,531 | ✅ yes (2.5 MB) – **used** |
| | `city_hour.csv` | 707,875 | ❌ no – not used |
| | `station_day.csv` | 108,035 | ❌ no – not used |
| | `station_hour.csv` | 2,589,083 | ❌ no – not used (210 MB, above GitHub's limit) |
| | `stations.csv` | 229 | ❌ no – not used |
| Urban Traffic Density in Cities | `futuristic_city_traffic.csv` | 1,219,567 | ✅ yes, compressed as `futuristic_city_traffic.csv.gz` (21 MB instead of 100 MB) – **used** |

The compressed traffic file is read directly by the code: there is no need to unzip it.
The missing files can be downloaded from Kaggle under the dataset names above; they are only needed for further exploration, not to run the project.

## Retrain / test

```bash
python train.py        # trains the 3 models, writes models/ and figures/ (about 1 minute on CPU)
python test_agents.py  # 11 automatic tests of every agent and the full pipeline
```

## Files

```
agents/            the four agents (one file each) + data_utils.py
train.py           training + evaluation + figures
test_agents.py     automatic tests
app.py             Streamlit interface
Project12_Demo.ipynb  step-by-step demo notebook (runs the app at the end)
models/            trained models, metrics.json, history used by the app
figures/           charts used in the report
report/            project report (Word + PDF; LaTeX version in report/latex/)
presentation/      PowerPoint
data/              the two Kaggle files used (see "Data")
```
