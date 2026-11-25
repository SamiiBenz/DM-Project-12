"""
common/split.py - Chronological split and scaling
=================================================
Part: evaluation protocol (BOUCHATAL Zakaria), used by all three models

Rule against data leakage: the past is used to learn, the future to test,
and the scaler only sees the training period.
"""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

import config


def chronological_split(df: pd.DataFrame, train: float = config.TRAIN_RATIO, val: float = config.VAL_RATIO):
    """Returns (train, val, test, cut dates), without any shuffling."""
    df = df.sort_index()
    i1, i2 = int(len(df) * train), int(len(df) * (train + val))
    parts = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    cuts = {k: (str(p.index.min()), str(p.index.max())) for k, p in zip(("train", "val", "test"), parts)}
    return (*parts, cuts)


def fit_scaler(train: pd.DataFrame, cols: list[str]) -> StandardScaler:
    return StandardScaler().fit(train[cols])
