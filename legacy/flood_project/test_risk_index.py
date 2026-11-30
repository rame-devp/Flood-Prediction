"""test_risk_index.py - tests for the scenario risk index module."""
import pytest
from scenario_risk_index import (
    calculate_risk_index, classify_risk, run_pipeline,
    SCENARIOS, LOCATIONS,
)


def risk(location, scenario):
    loc, scen = LOCATIONS[location], SCENARIOS[scenario]
    return calculate_risk_index(scen["rainfall"], scen["water_level"],
                                loc["elevation"], loc["distance_to_river"],
                                loc["historical_floods"])


# ---------- 1. Sample test cases (hand-calculated values) ----------
@pytest.mark.parametrize("location, scenario, expected", [
    ("Batticaloa Town", "Normal",  0.5215),
    ("Batticaloa Town", "Extreme", 0.8990),
    ("Kinniya",         "Extreme", 0.9095),
    ("Ampara Town",     "Normal",  0.4823),
    ("Trincomalee Town", "Heavy",  0.7472),
    ("Kalmunai",        "Climate Change", 0.8360),
])
def test_known_values(location, scenario, expected):
    assert risk(location, scenario) == pytest.approx(expected, abs=1e-4)


# ---------- 2. Edge cases for the formula ----------
def test_minimum_possible_is_zero():
    assert calculate_risk_index(0, 0, 100, 5000, 0) == 0.0


def test_maximum_possible_is_one():
    assert calculate_risk_index(200, 5.0, 0, 0, 10) == 1.0


def test_values_above_maximum_are_capped():
    assert calculate_risk_index(500, 9, 0, 0, 50) == 1.0


def test_negative_input_raises_error():
    with pytest.raises(ValueError):
        calculate_risk_index(-10, 1, 5, 200, 3)


# ---------- 3. Edge cases for classification (boundaries) ----------
@pytest.mark.parametrize("value, expected", [
    (0.0, "Low"), (0.2499, "Low"),
    (0.25, "Medium"), (0.4999, "Medium"),
    (0.50, "High"), (0.75, "High"),
    (0.7501, "Critical"), (1.0, "Critical"),
])
def test_classification_boundaries(value, expected):
    assert classify_risk(value)[0] == expected


@pytest.mark.parametrize("bad_value", [-0.1, 1.1])
def test_classification_rejects_out_of_range(bad_value):
    with pytest.raises(ValueError):
        classify_risk(bad_value)


# ---------- 4. Logical checks on the full results ----------
def test_all_results_between_0_and_1():
    df = run_pipeline()
    assert df["Risk_Index"].between(0, 1).all()


def test_row_count_is_30():
    assert len(run_pipeline()) == len(LOCATIONS) * len(SCENARIOS) == 30


def test_risk_increases_with_scenario_severity():
    order = ["Normal", "Moderate", "Heavy", "Climate Change", "Extreme"]
    for loc in LOCATIONS:
        values = [risk(loc, s) for s in order]
        assert values == sorted(values)


def test_kinniya_highest_ampara_lowest():
    for scen in SCENARIOS:
        ranking = sorted(LOCATIONS, key=lambda l: risk(l, scen))
        assert ranking[0] == "Ampara Town"
        assert ranking[-1] == "Kinniya"
