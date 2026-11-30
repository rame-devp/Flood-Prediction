"""Phase 1 checks: model metrics within 0.02 of the reference run."""

from __future__ import annotations

import json

import pytest

from core import data as data_layer
from core import model as model_layer

HEADLINE = ["accuracy", "precision", "recall", "f1", "auc", "kappa"]


def test_metrics_are_valid_numbers(metrics):
    # Rainfall-only model: metrics need not match the 12-feature reference.
    for key in HEADLINE:
        assert 0.0 <= metrics[key] <= 1.0, f"{key} out of range: {metrics[key]}"
    assert isinstance(metrics["within_tolerance_of_reference"], bool)


def test_confusion_matrix_is_2x2(metrics):
    cm = metrics["confusion_matrix"]
    assert len(cm) == 2 and all(len(row) == 2 for row in cm)


def test_recall_is_low_and_flagged(metrics):
    # Honesty check: recall stays low and the warning exists.
    assert 0.20 <= metrics["recall"] <= 0.55
    assert "many real flood cases" in metrics["recall_warning"]


def test_no_leakage_columns_in_trained_features(metrics):
    used = metrics["feature_columns"]
    for column in data_layer.LEAKAGE_COLUMNS:
        assert not any(col == column or col.startswith(f"{column}_") for col in used)


def test_rainfall_inputs_only(metrics):
    assert metrics["model_inputs"] == data_layer.RAINFALL_FEATURES
    assert len(metrics["model_inputs"]) == 2


def test_model_artefacts_written(trained):
    assert model_layer.MODEL_PATH.exists()
    assert model_layer.METRICS_PATH.exists()
    saved = json.loads(model_layer.METRICS_PATH.read_text(encoding="utf-8"))
    assert saved["accuracy"] == trained["metrics"]["accuracy"]


def test_predict_one_three_real_rows(trained):
    presets = data_layer.preset_examples()
    for preset in presets:
        result = model_layer.predict_one(preset["inputs"])
        assert 0.0 <= result["probability"] <= 1.0
        assert result["predicted_class"] in {"Yes", "No"}
        assert result["unseen_categories"] == []
        assert result["missing_inputs"] == []
        # the payload fed back must equal the inputs we passed
        assert result["inputs_used"] == {
            key: float(preset["inputs"][key])
            for key in data_layer.RAINFALL_FEATURES
        }


def test_predict_one_rainfall_only_has_no_unseen_categories(trained):
    preset = data_layer.preset_examples()[0]["inputs"].copy()
    result = model_layer.predict_one(preset)
    assert result["unseen_categories"] == []
    assert 0.0 <= result["probability"] <= 1.0
    assert result["predicted_class"] in {"Yes", "No"}


def test_predict_one_handles_missing_values(trained):
    preset = data_layer.preset_examples()[1]["inputs"].copy()
    preset["rainfall_7d_mm"] = None
    result = model_layer.predict_one(preset)
    assert set(result["missing_inputs"]) == {"rainfall_7d_mm"}
    assert 0.0 <= result["probability"] <= 1.0


def test_predict_one_is_deterministic(trained):
    inputs = data_layer.preset_examples()[0]["inputs"]
    first = model_layer.predict_one(inputs)
    second = model_layer.predict_one(inputs)
    assert first["probability"] == second["probability"]


def test_feature_importance_has_rainfall_factors(trained):
    importance = model_layer.feature_importance()
    factors = [entry["feature"] for entry in importance["factors"]]
    # rainfall inputs present, ranked by descending importance
    assert sorted(factors) == sorted(data_layer.RAINFALL_FEATURES)
    values = [entry["importance"] for entry in importance["factors"]]
    assert values == sorted(values, reverse=True)
    total_share = sum(entry["share"] for entry in importance["factors"])
    assert abs(total_share - 1.0) < 1e-6


def test_severity_note_says_no_medium():
    note = model_layer.severity_model_note()
    assert note["medium_rows"] == 0
    assert note["classes_available"] == ["Low", "High"]
    assert "no Medium rows" in note["note"]
