"""Tests - LSTM forecasting (BOUCHATAL Zakaria). Artificial data: tests of the code only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from lstm.time_series import add_time_features, make_sequences  # noqa: E402


def _toy(n=100):
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    return pd.DataFrame({"a": np.arange(n, dtype=float), "y": np.arange(n, dtype=float) * 2}, index=idx)


def test_sequences_shape_and_alignment():
    X, y, idx = make_sequences(_toy(), ["a"], ["y"], window=24, horizon=1)
    assert X.shape == (76, 24, 1) and X[0, -1, 0] == 23 and y[0, 0] == 48


def test_sequences_skip_missing_values():
    df = _toy()
    df.iloc[50, 0] = np.nan
    X, _, _ = make_sequences(df, ["a"], ["y"], window=24)
    assert not np.isnan(X).any() and len(X) == 52


def test_cyclic_hour_encoding():
    f = add_time_features(_toy(24))
    assert f["hour_sin"].iloc[0] == pytest.approx(0) and f["hour_cos"].iloc[0] == pytest.approx(1)


def test_lstm_output_shape():
    from lstm.lstm_model import build_lstm
    assert build_lstm(24, 12).predict(np.zeros((3, 24, 12), "float32"), verbose=0).shape == (3, 2)


@pytest.mark.skipif(not config.METRICS_FILE.exists(), reason="model not trained")
def test_lstm_saved_and_evaluated():
    import json
    m = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    assert config.LSTM_MODEL_FILE.exists() and config.LSTM_24H_MODEL_FILE.exists()
    assert "LSTM" in m["lstm"]["test_metrics"]["pm25"] and "LSTM" in m["lstm_24h"]["test_metrics"]["pm25_fwd24"]
    assert "lstm_delhi" in m


@pytest.mark.skipif(not config.PREDICTIONS_FILE.exists(), reason="model not trained")
def test_forecasts_cover_the_three_periods():
    p = pd.read_csv(config.PREDICTIONS_FILE)
    assert set(p["split"]) == {"train", "val", "test"} and "pm25_fwd24_pred" in p
