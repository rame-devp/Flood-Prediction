"""Evaluation metrics used across the spatial, temporal and hybrid models.

Covers proposal Table 8:
  * classification - Accuracy, macro F1 / Precision / Recall, Cohen's Kappa,
    AUC (one-vs-rest, macro), Critical Success Index (CSI) and calibration
    (multiclass Brier score and expected calibration error)
  * forecasting    - RMSE, MAE, Nash-Sutcliffe Efficiency (NSE) and CSI for
    heavy-rain events, reported per lead time
  * multicollinearity - Variance Inflation Factor (FR-06)
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def csi(hit_true: np.ndarray, hit_pred: np.ndarray) -> float:
    """Critical Success Index = hits / (hits + misses + false alarms)."""
    hit_true = np.asarray(hit_true, dtype=bool)
    hit_pred = np.asarray(hit_pred, dtype=bool)
    hits = np.sum(hit_true & hit_pred)
    misses = np.sum(hit_true & ~hit_pred)
    false_alarms = np.sum(~hit_true & hit_pred)
    denominator = hits + misses + false_alarms
    return float(hits / denominator) if denominator else float("nan")


def expected_calibration_error(
    y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    """ECE on the top-class probability (0 = perfectly calibrated)."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    one_hot = np.eye(probabilities.shape[1])[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def classification_metrics(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    class_names: Sequence[str],
    flood_classes: Sequence[int] = (1, 2),
    y_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full Table 8 classification metrics for a multi-class severity model.

    ``flood_classes`` are the class indices counted as a flood "hit" for CSI
    (Medium and High by default). ``y_pred`` is the class each row was given,
    when that is not simply the likeliest one.
    """
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    y_pred = probabilities.argmax(axis=1) if y_pred is None else y_pred
    labels = list(range(len(class_names)))
    present = np.unique(y_true)
    try:
        if len(present) == len(labels):
            auc = roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro")
        else:
            auc = float("nan")
    except ValueError:
        auc = float("nan")
    flood_true = np.isin(y_true, flood_classes)
    flood_pred = np.isin(y_pred, flood_classes)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "auc_ovr_macro": round(float(auc), 4),
        "csi_flood": round(csi(flood_true, flood_pred), 4),
        "brier_multiclass": round(multiclass_brier(y_true, probabilities), 4),
        "expected_calibration_error": round(expected_calibration_error(y_true, probabilities), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": classification_report(
            y_true, y_pred, labels=labels, target_names=list(class_names),
            output_dict=True, zero_division=0,
        ),
    }


def nash_sutcliffe(observed: np.ndarray, simulated: np.ndarray) -> float:
    """NSE: 1 is perfect, 0 equals predicting the observed mean, < 0 is worse."""
    observed = np.asarray(observed, dtype=float)
    simulated = np.asarray(simulated, dtype=float)
    denominator = np.sum((observed - observed.mean()) ** 2)
    if denominator == 0:
        return float("nan")
    return float(1.0 - np.sum((observed - simulated) ** 2) / denominator)


def forecast_metrics(
    observed: np.ndarray, predicted: np.ndarray, event_threshold: float | None = None
) -> dict[str, float]:
    """RMSE / MAE / NSE (+ CSI for values >= ``event_threshold``) for one lead time."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    result = {
        "rmse": round(float(np.sqrt(mean_squared_error(observed, predicted))), 4),
        "mae": round(float(mean_absolute_error(observed, predicted)), 4),
        "nse": round(nash_sutcliffe(observed, predicted), 4),
    }
    if event_threshold is not None:
        result["event_threshold"] = event_threshold
        result["event_csi"] = round(csi(observed >= event_threshold, predicted >= event_threshold), 4)
        result["observed_events"] = int(np.sum(observed >= event_threshold))
    return result


def variance_inflation_factors(frame: pd.DataFrame) -> pd.DataFrame:
    """VIF for each numeric column (> 5 moderate, > 10 high multicollinearity)."""
    numeric = frame.astype(float)
    numeric = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)
    rows = []
    for column in numeric.columns:
        y = numeric[column].to_numpy()
        X = numeric.drop(columns=column).to_numpy()
        X = np.column_stack([np.ones(len(X)), X])
        coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
        residual = y - X @ coefficients
        r_squared = 1.0 - residual.var() / y.var() if y.var() else 0.0
        vif = float("inf") if r_squared >= 1 else 1.0 / (1.0 - r_squared)
        rows.append({
            "feature": column,
            "vif": round(vif, 3),
            "flag": "high (>10)" if vif > 10 else "moderate (>5)" if vif > 5 else "ok",
        })
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
