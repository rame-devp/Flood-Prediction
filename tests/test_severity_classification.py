"""Regression checks for the synthetic-label Low/High severity prototype."""

from __future__ import annotations

import json

import joblib
import pandas as pd

import step6_severity_classification as severity


def test_severity_training_reports_only_available_classes(tmp_path, monkeypatch):
    monkeypatch.setattr(severity, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(severity, "MODEL_PATH", tmp_path / "severity_model.joblib")
    monkeypatch.setattr(severity, "METRICS_PATH", tmp_path / "severity_metrics.json")
    monkeypatch.setattr(severity, "CONFUSION_PATH", tmp_path / "confusion.png")
    monkeypatch.setattr(severity, "IMPORTANCE_PATH", tmp_path / "importance.png")
    monkeypatch.setattr(severity, "IMPORTANCE_CSV_PATH", tmp_path / "importance.csv")
    monkeypatch.setattr(severity, "LEGACY_CONFUSION_PATH", tmp_path / "legacy_confusion.png")
    monkeypatch.setattr(severity, "LEGACY_IMPORTANCE_PATH", tmp_path / "legacy_importance.png")

    result = severity.train_and_evaluate()
    payload = result["payload"]
    metrics = payload["metrics"]

    assert payload["classes_present"] == ["Low", "High"]
    assert payload["classes_absent"] == ["Medium"]
    assert payload["class_counts"] == {"Low": 2745, "Medium": 0, "High": 277}
    assert payload["synthetic_rows"] is True
    assert payload["training_rows"] == 2115
    assert payload["test_rows"] == 907
    assert metrics["confusion_matrix_labels"] == ["Low", "High"]
    assert metrics["confusion_matrix"] == [[785, 39], [43, 40]]
    assert metrics["accuracy"] == 0.9095920617420066
    assert metrics["high_recall"] == 0.4819277108433735
    assert set(payload["features"]).isdisjoint(
        {"severity", "inundation_area_sqm", "flood_risk_score"}
    )

    saved = json.loads((tmp_path / "severity_metrics.json").read_text(encoding="utf-8"))
    assert saved["status"] == "two_class_prototype_on_synthetic_labels"
    assert "No Medium examples exist" in saved["limitations"][1]
    assert all(
        (tmp_path / name).exists()
        for name in (
            "severity_model.joblib",
            "severity_metrics.json",
            "confusion.png",
            "importance.png",
            "importance.csv",
            "legacy_confusion.png",
            "legacy_importance.png",
        )
    )

    saved_bundle = joblib.load(tmp_path / "severity_model.joblib")
    sample = pd.read_csv(severity.DATASET_PATH)[severity.FEATURE_COLUMNS].head(5)
    predictions = saved_bundle["pipeline"].predict(sample)
    assert set(predictions).issubset({"Low", "High"})
