"""
common/results.py - Reading and writing the shared result files
===============================================================
Each part writes ITS section of reports/metrics.json ("lstm", "linear",
"logistic") and of reports/eda_summary.json without overwriting the others.
"""
from __future__ import annotations

import json
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_json(path: Path, sections: dict) -> None:
    data = read_json(path)
    data.update(sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
