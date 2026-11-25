"""Tests - linear regression (BENZETTA Sami). Artificial data: tests of the code only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from common.loading import load_urban_traffic  # noqa: E402
from linear_regression import linear_model  # noqa: E402
from linear_regression.traffic_data import review_urban_traffic, traffic_to_hourly  # noqa: E402


def test_ols_recovers_known_coefficient():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 7, 2000)
    df = pd.DataFrame({"traffic_k": x, "no2": 10 + 0.8 * x + rng.normal(0, 0.5, 2000)})
    _, table = linear_model.fit_ols(df, "no2", ["traffic_k"])
    assert table.loc["traffic_k", "coef"] == pytest.approx(0.8, abs=0.05) and table.loc["traffic_k", "p_value"] < 1e-6


def test_traffic_duplicates_merged_and_kelvin_converted():
    t = pd.to_datetime(["2016-01-01 00:00", "2016-01-01 00:00", "2016-01-01 01:00"])
    raw = pd.DataFrame({"datetime": t, "traffic_volume": [500, 500, 700], "temp": [273.15, 273.15, 0.0],
                        "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 10, "holiday": "None"})
    h = traffic_to_hourly(raw)
    assert len(h) == 2 and h["temp_c"].iloc[0] == pytest.approx(0) and np.isnan(h["temp_c"].iloc[1])


def test_sklearn_predictions_non_negative():
    df = pd.DataFrame({"traffic_k": [0, 1, 2, 3.0], "no2": [1, 2, 3, 4.0]})
    m = linear_model.fit_sklearn(df, "no2", ["traffic_k"])
    _, p = linear_model.predict(m, df, ["traffic_k"])
    assert (p >= 0).all()


@pytest.mark.skipif(not config.URBAN_TRAFFIC_FILE.exists(), reason="Kaggle dataset not downloaded")
def test_urban_traffic_density_is_not_alignable():
    rev = review_urban_traffic(load_urban_traffic(config.URBAN_TRAFFIC_FILE))
    assert rev["has_full_timestamp"] is False and "MetropolisX" in rev["cities"]


@pytest.mark.skipif(not config.LINEAR_MODELS_FILE.exists(), reason="model not trained")
def test_linear_saved():
    import joblib
    assert {"no2_multiple", "pm25_multiple"} <= set(joblib.load(config.LINEAR_MODELS_FILE)["models"])
