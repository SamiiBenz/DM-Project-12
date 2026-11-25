"""
config.py - Shared configuration
================================
Project 12: Environmental Surveillance & Air Quality

Every constant (paths, study area, thresholds, hyperparameters, feature
lists) is defined once here, so that the three model parts and the
multi-agent system all use exactly the same values.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "saved_models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Raw data (created by common/download_data.py)
EPA_PM25_FILE = RAW_DIR / "epa_pm25_hourly_mn.csv"              # US EPA AQS, parameter 88101
EPA_NO2_FILE = RAW_DIR / "epa_no2_hourly_mn.csv"                # US EPA AQS, parameter 42602
TRAFFIC_FILE = RAW_DIR / "Metro_Interstate_Traffic_Volume.csv"  # UCI, real I-94 traffic
INDIA_FILE = RAW_DIR / "city_hour.csv"                          # Kaggle Air Quality Data in India
URBAN_TRAFFIC_FILE = RAW_DIR / "futuristic_city_traffic.csv"    # Kaggle Urban Traffic Density

# Prepared data
DELHI_FILE = PROCESSED_DIR / "delhi_hourly.csv"

# ---------------------------------------------------------------------------
# 2. Official sources
# ---------------------------------------------------------------------------
EPA_BASE_URL = "https://aqs.epa.gov/aqsweb/airdata"
UCI_TRAFFIC_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
KAGGLE_INDIA = "rohanrao/air-quality-data-in-india"
KAGGLE_URBAN_TRAFFIC = "tanishqdublish/urban-traffic-density-in-cities"
KAGGLE_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/{ref}"

# ---------------------------------------------------------------------------
# 3. Main study area and period (Minneapolis, I-94 corridor)
# ---------------------------------------------------------------------------
STATE_CODE = "27"                 # Minnesota
COUNTY_CODES = ("053", "123")     # Hennepin (Minneapolis), Ramsey (Saint Paul)
STUDY_SITE = "27-053-0962"        # EPA station "Minneapolis Near Road I-35/I-94"
STUDY_YEARS = list(range(2013, 2019))
AQS_PARAM_PM25 = "88101"
AQS_PARAM_NO2 = "42602"
INDIA_CITY = "Delhi"              # city used for the experiments on the Indian data

# ---------------------------------------------------------------------------
# 4. Documented risk thresholds
# ---------------------------------------------------------------------------
# US EPA AQI (40 CFR Part 58, Appendix G, PM2.5 revision of 6 May 2024)
AQI_PM25_BREAKPOINTS = [0.0, 9.0, 35.4, 55.4]   # ug/m3, 24 h mean
AQI_NO2_BREAKPOINTS = [0, 53, 100, 360]         # ppb, 1 h mean
# WHO global air quality guidelines (2021)
WHO_PM25_24H = 15.0                             # ug/m3, 24 h mean
# Indian National AQI (CPCB): PM2.5 24 h mean above 90 ug/m3 = "Poor" or worse
CPCB_PM25_POOR = 90.0
# Risk classes for the NEXT 24 HOURS (Minneapolis):
#   0 Low      : mean PM2.5 <= 9 ug/m3 AND max NO2 <= 53 ppb (EPA AQI "Good")
#   1 Moderate : between Low and High
#   2 High     : mean PM2.5 > 15 ug/m3 (WHO 2021) OR max NO2 > 100 ppb (EPA AQI "USG")
RISK_LABELS = ["Low", "Moderate", "High"]
FORECAST_HOURS = 24               # alert horizon

# ---------------------------------------------------------------------------
# 5. Chronological split (no data leakage)
# ---------------------------------------------------------------------------
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15             # test = remaining 0.15

# ---------------------------------------------------------------------------
# 6. Models
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
LSTM_WINDOW = 24          # hours of history given to the LSTM
LSTM_HORIZON = 1          # target row = t + 1 h (the next-day targets are stored on that row)
LSTM_UNITS = 64
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 64
# Two Minneapolis LSTMs with the same inputs:
#   next-hour model : PM2.5 and NO2 at t+1 h
#   next-day model  : mean PM2.5 and maximum NO2 over t+1 .. t+24 (used by the alert)
LSTM_TARGETS = ["pm25", "no2"]
LSTM_TARGETS_24H = ["pm25_fwd24", "no2_fwd24max"]
LSTM_TARGETS_DELHI = ["pm25", "no2"]
LSTM_FEATURES = ["pm25", "no2", "traffic_k", "temp_c", "rain_1h", "snow_1h", "clouds_all",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday"]
LSTM_FEATURES_DELHI = ["pm25", "no2", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]

LSTM_MODEL_FILE = MODELS_DIR / "lstm_minneapolis_1h.keras"
LSTM_META_FILE = MODELS_DIR / "lstm_minneapolis_1h_meta.joblib"
LSTM_24H_MODEL_FILE = MODELS_DIR / "lstm_minneapolis_24h.keras"
LSTM_24H_META_FILE = MODELS_DIR / "lstm_minneapolis_24h_meta.joblib"
LSTM_DELHI_FILE = MODELS_DIR / "lstm_delhi.keras"
LINEAR_MODELS_FILE = MODELS_DIR / "linear_regression.joblib"
LOGISTIC_MODELS_FILE = MODELS_DIR / "logistic_regression.joblib"

# Results written by the code
METRICS_FILE = REPORTS_DIR / "metrics.json"
EDA_FILE = REPORTS_DIR / "eda_summary.json"
PREDICTIONS_FILE = REPORTS_DIR / "lstm_predictions.csv"
DEMO_FILE = REPORTS_DIR / "demo_scenarios.json"
