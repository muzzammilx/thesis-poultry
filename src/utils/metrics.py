"""Metric helpers shared by training and evaluation (framework-agnostic: numpy in)."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, confusion_matrix, roc_auc_score,
)


def classification_metrics(y_true, y_pred, labels, y_prob=None) -> dict:
    """Four-class (or binary) metrics from integer arrays."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=range(len(labels)), zero_division=0)),
        "per_class_recall": {
            labels[i]: float(r) for i, r in enumerate(
                recall_score(y_true, y_pred, average=None, labels=range(len(labels)), zero_division=0)
            )
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(labels))).tolist(),
        "n": int(len(y_true)),
    }
    # AUC only for the binary case with probabilities
    if y_prob is not None and len(labels) == 2:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_prob)))
        except Exception:  # noqa: BLE001
            out["roc_auc"] = None
    return out


def collapse_to_binary(pred_idx, healthy_idx: int):
    """Collapse a 4-class prediction to binary: 0 = healthy, 1 = unhealthy.
    Used for the cross-dataset (Mendeley) test, whose ground truth is binary."""
    pred_idx = np.asarray(pred_idx)
    return np.where(pred_idx == healthy_idx, 0, 1)
