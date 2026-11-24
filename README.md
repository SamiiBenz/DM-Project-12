# Project 12 - Environmental Surveillance & Air Quality

Multi-agent system (DataAgent, TrafficAgent, ForecastAgent, AlertAgent, CoordinatorAgent) that forecasts PM2.5 / NO2 for the next day (LSTM),
measures the traffic-PM2.5 association (linear regression), estimates the probability of a pollution peak (logistic regression) and recommends a restriction level.

**Data:** DEAP dataset (free, MIT licence) - `data/deap-us-cities/city_pollution_data.csv` (31 US cities, 2019-01-01 to 2020-12-11). PM2.5 is in US AQI points (our reading).

## How to run
1. Open `Project12_Air_Quality.ipynb` in Jupyter (Anaconda) -> *Restart & Run All*. The last cells start the interface at http://127.0.0.1:8050.
2. Or in a terminal inside this folder: `python run_app.py` (interface), `python train.py` (retrain + metrics + figures).
3. Refresh deliverables: `python build_notebook.py`, `python report/build_report.py`, `python report/build_report_docx.py` (Word), `python presentation/build_pptx.py`.

Requirements: Python 3, numpy, pandas, matplotlib (no deep-learning library needed; LSTM written in NumPy).

## Files
- `src/data.py` data loading/cleaning/windows - `src/models.py` LSTM, linear and logistic regression, metrics - `src/agents.py` the agents and `AirQualitySystem` - `src/app.py` web interface - `src/viz.py` figures
- `report/Project12_Report.pdf`, `presentation/Project12_Presentation.pptx`, `DM_projects.pdf` (original brief)

## Honest summary of results (test period Aug-Dec 2020)
LSTM beats "tomorrow = today" (PM2.5 R2 0.30 vs 0.12; NO2 0.42 vs 0.22). Alert model: AUC 0.805 vs 0.738, F1 0.555 vs 0.558 (no better). Traffic effect not identifiable (negative coefficient) -> the Coordinator uses an assumed 20% traffic share.
