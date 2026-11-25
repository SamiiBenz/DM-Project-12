"""Tests - shared code (data collection, split, metrics). The small series built
here are only used to test the code."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.download_data import REQUIRED_EPA_COLUMNS, filter_epa_zip  # noqa: E402
from common.metrics import binary_metrics, classification_metrics, regression_metrics  # noqa: E402
from common.split import chronological_split  # noqa: E402


def test_epa_filter_keeps_only_twin_cities(tmp_path):
    header = ",".join(f'"{c}"' for c in REQUIRED_EPA_COLUMNS)
    rows = []
    for st, co in [("27", "053"), ("27", "123"), ("27", "037"), ("06", "053")]:
        v = {c: "x" for c in REQUIRED_EPA_COLUMNS} | {"State Code": st, "County Code": co}
        rows.append(",".join(v[c] for c in REQUIRED_EPA_COLUMNS))
    z = tmp_path / "h.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("h.csv", header + "\n" + "\n".join(rows) + "\n")
    assert set(filter_epa_zip(z, "27", ("053", "123"))["County Code"]) == {"053", "123"}


def test_split_is_chronological():
    df = pd.DataFrame({"a": range(100)}, index=pd.date_range("2020-01-01", periods=100, freq="h"))
    tr, va, te, _ = chronological_split(df, 0.7, 0.15)
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()


def test_metrics():
    assert regression_metrics([1, 2, 3], [1, 2, 5])["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert classification_metrics([0, 1, 2, 2], [0, 1, 2, 1])["recall_per_class"][2] == 0.5
    b = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert b["precision"] == 0.5 and b["recall"] == 0.5 and b["tp"] == 1
