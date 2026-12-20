"""Tests for the proposal-aligned evaluation, severity, temporal and dashboard code."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import evaluation, severity
from scripts import train_temporal_lstm as temporal


# ------------------------------------------------------------ evaluation
def test_csi_counts_hits_misses_false_alarms():
    truth = np.array([1, 1, 0, 0, 1])
    pred = np.array([1, 0, 1, 0, 1])
    # hits 2, misses 1, false alarms 1 -> 2 / 4
    assert evaluation.csi(truth, pred) == pytest.approx(0.5)


def test_nse_perfect_and_mean():
    observed = np.array([1.0, 2.0, 3.0, 4.0])
    assert evaluation.nash_sutcliffe(observed, observed) == pytest.approx(1.0)
    assert evaluation.nash_sutcliffe(observed, np.full(4, observed.mean())) == pytest.approx(0.0)


def test_forecast_metrics_reports_event_csi():
    result = evaluation.forecast_metrics(np.array([0, 30, 5]), np.array([0, 28, 26]), event_threshold=25)
    assert set(result) >= {"rmse", "mae", "nse", "event_csi"}
    assert result["observed_events"] == 1


def test_vif_flags_collinear_columns():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    frame = pd.DataFrame({"a": a, "b": a * 2 + rng.normal(scale=0.01, size=300), "c": rng.normal(size=300)})
    vif = evaluation.variance_inflation_factors(frame).set_index("feature")
    assert vif.loc["a", "vif"] > 10 and vif.loc["c", "vif"] < 2


def test_classification_metrics_three_classes():
    y = np.array([0, 1, 2, 0, 1, 2])
    probs = np.eye(3)[y] * 0.9 + 0.1 / 3
    metrics = evaluation.classification_metrics(y, probs, severity.CLASS_NAMES)
    assert metrics["f1_macro"] == 1.0
    assert metrics["csi_flood"] == 1.0
    assert len(metrics["confusion_matrix"]) == 3


# ------------------------------------------------------------ temporal sequences
def test_make_sequences_shapes_and_gap_skip():
    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    data = pd.DataFrame({"site": "A", "date": dates, "rainfall_mm": np.arange(40.0),
                         "discharge_m3s": np.ones(40)})
    data.loc[20, "rainfall_mm"] = np.nan  # an unfilled gap
    X, y, meta = temporal.make_sequences(data, "rainfall_mm")
    assert X.shape[1:] == (temporal.LOOKBACK, 4)
    assert y.shape[1] == temporal.HORIZON
    full = 40 - temporal.LOOKBACK - temporal.HORIZON + 1
    assert len(X) < full  # windows touching the gap are skipped
    assert np.isfinite(X).all() and np.isfinite(y).all()
    # The target is the value after the last input day.
    first = meta.iloc[0]
    assert pd.Timestamp(first["first_target_date"]) == dates[temporal.LOOKBACK]


def test_scaler_round_trip():
    X = np.random.default_rng(1).random((10, temporal.LOOKBACK, 4)).astype("float32")
    y = np.array([[0.0, 5.0, 50.0]] * 10)
    scaler = temporal.Scaler().fit(X, y)
    assert np.allclose(scaler.y_inverse(scaler.y(y)), y, atol=1e-4)
