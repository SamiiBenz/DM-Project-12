"""Tests - logistic regression (HASSINE Imane). Artificial data: tests of the code only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from logistic_regression import logistic_model  # noqa: E402
from logistic_regression.risk_classes import add_risk_labels, add_rolling_features, risk_class  # noqa: E402


def test_risk_thresholds():
    assert risk_class(9.0, 53) == 0 and risk_class(9.1, 10) == 1 and risk_class(5, 54) == 1
    assert risk_class(15.1, 10) == 2 and risk_class(5, 101) == 2 and risk_class(np.nan, 1) == -1


def test_rolling_mean_uses_only_past():
    df = pd.DataFrame({"pm25": [0.0] * 30 + [100.0], "no2": 1.0}, index=pd.date_range("2020-01-01", periods=31, freq="h"))
    assert add_rolling_features(df)["pm25_24h"].iloc[29] == 0.0


def test_next24_target_does_not_overlap_the_past():
    # PM2.5 = 0 for 48 h, then 30: at hour 47 the last 24 h are clean but the next 24 h are High
    df = pd.DataFrame({"pm25": [0.0] * 48 + [30.0] * 30, "no2": 1.0},
                      index=pd.date_range("2020-01-01", periods=78, freq="h"))
    d = add_risk_labels(df)
    assert d["risk"].iloc[47] == 0 and d["risk_next24"].iloc[47] == 2 and d["risk_next24"].iloc[22] == 0


def test_logistic_outputs_probabilities():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=600)})
    X["risk_next24"] = np.digitize(X["a"], [-0.5, 0.8]).astype(float)
    p = logistic_model.fit(X, ["a"]).predict_proba(X[["a"]])
    assert p.shape == (600, 3) and np.allclose(p.sum(axis=1), 1)


def test_alert_message():
    assert logistic_model.alert_message(0.4, 0.5) is None
    assert "not a medical diagnosis" in logistic_model.alert_message(0.9, 0.5)


@pytest.mark.skipif(not config.LOGISTIC_MODELS_FILE.exists(), reason="model not trained")
def test_logistic_saved():
    import joblib
    b = joblib.load(config.LOGISTIC_MODELS_FILE)
    assert "pm25_next24_pred" in b["system_features"] and 0 < b["alert_threshold_system"] < 1 and "delhi" in b
