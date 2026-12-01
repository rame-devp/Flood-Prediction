"""Phase 1 checks: dataset facts the website depends on."""

from __future__ import annotations

import pandas as pd

from core import data as data_layer


def test_columns_exist():
    data = data_layer.load_eastern_data()
    for column in data_layer.FEATURE_COLUMNS:
        assert column in data.columns, f"missing model input: {column}"
    assert data_layer.TARGET_COLUMN in data.columns
    assert "severity" in data_layer.load_severity_data().columns


def test_leakage_columns_excluded_from_inputs():
    for column in data_layer.LEAKAGE_COLUMNS:
        assert column not in data_layer.FEATURE_COLUMNS
    # The leakage columns do exist in the CSV - that is why they must be
    # excluded explicitly.
    data = data_layer.load_eastern_data()
    for column in data_layer.LEAKAGE_COLUMNS:
        assert column in data.columns


def test_slope_and_tri_do_not_exist():
    data = data_layer.load_eastern_data()
    for column in data_layer.ABSENT_COLUMNS:
        assert column not in data.columns
        assert column not in data_layer.FEATURE_COLUMNS


def test_contract_verifies():
    summary = data_layer.verify_contract()
    assert summary["rows"] == 3022
    assert summary["district_counts"] == {
        "Ampara": 994,
        "Batticaloa": 1028,
        "Trincomalee": 1000,
    }
    assert summary["all_synthetic"] is True


def test_every_row_is_synthetic():
    data = data_layer.load_eastern_data()
    assert data["is_synthetic"].all()


def test_severity_has_no_medium_rows():
    counts = data_layer.severity_summary()
    assert counts == {"Low": 2745, "Medium": 0, "High": 277}


def test_severity_derived_from_inundation_area():
    data = data_layer.load_severity_data()
    low = data[data["severity"] == "Low"]
    high = data[data["severity"] == "High"]
    assert (low["inundation_area_sqm"] < 100).all()
    assert (high["inundation_area_sqm"] > 500).all()


def test_rainfall_feature_bounds_known():
    bounds = data_layer.feature_bounds()
    assert set(bounds["numeric"]) == set(data_layer.RAINFALL_FEATURES)
    for col in data_layer.RAINFALL_FEATURES:
        assert bounds["numeric"][col]["min"] >= 0
        assert bounds["numeric"][col]["max"] > bounds["numeric"][col]["min"]


def test_scenario_percentiles_come_from_real_chirps():
    pct = data_layer.scenario_rainfall_percentiles()
    assert abs(pct["p50"] - 10.284) < 0.01
    assert abs(pct["p75"] - 37.954) < 0.01
    assert abs(pct["p90"] - 89.327) < 0.01
    assert abs(pct["p99"] - 227.305) < 0.01
    assert abs(pct["max"] - 508.6) < 0.01
    assert pct["p50"] < pct["p75"] < pct["p90"] < pct["p99"] < pct["max"]


def test_7day_rainfall_windows_are_complete():
    # 6 towns x every day with 6 earlier days present (checked independently on 2026-12-01)
    assert len(data_layer.real_7day_rainfall()) == 25710


def test_district_summary_is_real_data():
    summary = data_layer.district_summary()
    assert set(summary) == {"Ampara", "Batticaloa", "Trincomalee"}
    for district, values in summary.items():
        assert values["rows"] > 0
        assert 0 < values["nearest_evac_km_mean"] < 50
        assert values["source"] == "eastern_sl_flood_data.csv"


def test_preset_examples_are_real_rows():
    presets = data_layer.preset_examples()
    assert len(presets) == 3
    source = data_layer.load_eastern_data()
    for preset in presets:
        assert len(preset["inputs"]) == len(data_layer.RAINFALL_FEATURES)
        row = source[source["record_id"] == preset["record_id"]]
        assert len(row) == 1, f"record {preset['record_id']} not in CSV"
        # the payload must match the CSV values exactly
        csv_row = row.iloc[0]
        for column, value in preset["inputs"].items():
            assert abs(float(csv_row[column]) - float(value)) < 1e-9
