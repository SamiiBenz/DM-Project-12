"""
common/metrics.py - Evaluation metrics
======================================
Part: evaluation protocol (BOUCHATAL Zakaria), used by all three models
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)


def regression_metrics(y_true, y_pred) -> dict:
    """MAE = mean absolute error; RMSE = penalises large errors more (so missed
    peaks); R2 = share of the variance explained."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


def classification_metrics(y_true, y_pred, labels=(0, 1, 2)) -> dict:
    labels = list(labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_per_class": precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "recall_per_class": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "f1_per_class": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "support": [int((np.asarray(y_true) == k).sum()) for k in labels],
    }


def binary_metrics(y_true, y_pred) -> dict:
    """Metrics for a yes/no alert (1 = alert)."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp, fp = int(((y_pred == 1) & (y_true == 1)).sum()), int(((y_pred == 1) & (y_true == 0)).sum())
    fn, tn = int(((y_pred == 0) & (y_true == 1)).sum()), int(((y_pred == 0) & (y_true == 0)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / max(len(y_true), 1), "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
