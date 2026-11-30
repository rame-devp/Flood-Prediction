"""test_risk_service.py - tests for the backend logic (no server needed).

Run from the backend folder:
    python -m pytest test_risk_service.py -v
"""
import numpy as np
import pytest

import risk_service as svc


# ---------- Risk index: project locations and scenarios ----------
@pytest.mark.parametrize("location, scenario, expected, level, color", [
    ("Batticaloa Town", "Normal",  0.5215, "High",     "orange"),
    ("Kinniya",         "Extreme", 0.9095, "Critical", "red"),
    ("Ampara Town",     "Normal",  0.4823, "Medium",   "yellow"),
    ("Trincomalee Town", "Heavy",  0.7472, "High",     "orange"),
])
def test_project_locations_and_scenarios(location, scenario, expected, level, color):
    result = svc.compute_risk_response({"location": location, "scenario": scenario})
    assert result["risk_index"] == pytest.approx(expected, abs=1e-4)
    assert result["severity"] == level
    assert result["alert_color"] == color


def test_custom_values_match_project_values():
    result = svc.compute_risk_response({
        "elevation_m": 5, "distance_to_river_m": 200, "historical_floods": 8,
        "scenario_rainfall": 50, "water_level": 1.2,
    })
    assert result["risk_index"] == pytest.approx(0.5215, abs=1e-4)
    assert result["location"] == "Custom location"
    assert result["scenario"] == "Custom scenario"


def test_breakdown_adds_up_to_risk_index():
    result = svc.compute_risk_response({"location": "Kalmunai", "scenario": "Heavy"})
    total = sum(item["contribution"] for item in result["breakdown"])
    assert total == pytest.approx(result["risk_index"], abs=1e-3)
    assert len(result["breakdown"]) == 5


# ---------- Risk index: bad input ----------
def test_unknown_location_raises():
    with pytest.raises(ValueError):
        svc.compute_risk_response({"location": "Colombo", "scenario": "Normal"})


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        svc.compute_risk_response({"location": "Kinniya", "scenario": "Tsunami"})


def test_missing_location_data_raises():
    with pytest.raises(ValueError):
        svc.compute_risk_response({"scenario": "Normal", "elevation_m": 5})


def test_missing_scenario_data_raises():
    with pytest.raises(ValueError):
        svc.compute_risk_response({"location": "Kinniya", "scenario_rainfall": 100})


def test_negative_value_raises():
    with pytest.raises(ValueError):
        svc.compute_risk_response({
            "elevation_m": -5, "distance_to_river_m": 200, "historical_floods": 8,
            "scenario_rainfall": 50, "water_level": 1.2,
        })


# ---------- Matrix ----------
def test_matrix_has_30_records():
    records = svc.risk_matrix_records()
    assert len(records) == 30
    assert {"Location", "Scenario", "Risk_Index", "Risk_Level"} <= set(records[0])


# ---------- Model helper (stub model, no real LightGBM needed) ----------
class StubModel:
    classes_ = [0, 1, 2]

    def predict_proba(self, rows):
        assert list(rows.columns) == svc.FEATURES
        return np.array([[0.1, 0.7, 0.2]])


def test_run_model_returns_label_and_probabilities():
    values = {name: 1.0 for name in svc.FEATURES}
    label, probabilities = svc.run_model(StubModel(), values)
    assert label == "Medium"
    assert [round(p, 6) for p in probabilities] == [0.1, 0.7, 0.2]


class BinaryStubModel:
    classes_ = [0, 2]
    feature_names_in_ = [
        "elevation_m",
        "distance_to_river_m",
        "rainfall_7d_mm",
        "ndvi",
    ]

    def predict_proba(self, rows):
        assert list(rows.columns) == self.feature_names_in_
        assert rows.iloc[0]["rainfall_7d_mm"] == 1.0
        return np.array([[0.25, 0.75]])


def test_run_model_aligns_probabilities_when_a_class_is_absent():
    values = {name: 1.0 for name in svc.FEATURES}
    label, probabilities = svc.run_model(BinaryStubModel(), values)
    assert label == "High"
    assert probabilities == [0.25, 0.0, 0.75]
