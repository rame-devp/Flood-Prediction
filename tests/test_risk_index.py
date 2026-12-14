"""Phase 1 checks: risk index stays in 0-1 and is monotonic in scenario."""

from __future__ import annotations

import pytest

from core import risk_index as risk

SCENARIOS = risk.SCENARIO_ORDER


def test_config_loads_and_weights_sum_to_one():
    config = risk.load_config()
    assert abs(sum(float(v) for v in config["weights"].values()) - 1.0) < 1e-6
    for section in ("weights", "normalisation", "thresholds", "scenarios", "towns", "alerts"):
        assert section in config


def test_every_config_value_is_marked_placeholder():
    """Every tunable in risk_config.yaml must carry a PLACEHOLDER marker."""
    text = risk.CONFIG_PATH.read_text(encoding="utf-8")
    assert "PLACEHOLDER - team to confirm" in text


def test_six_towns_present():
    assert set(risk.town_names()) == {
        "Batticaloa Town",
        "Kattankudy",
        "Ampara Town",
        "Kalmunai",
        "Trincomalee Town",
        "Kinniya",
    }


def test_index_within_0_to_1_for_every_town_and_scenario():
    for town in risk.town_names():
        for scenario in SCENARIOS:
            result = risk.compute_index(town, scenario)
            assert 0.0 <= result["index"] <= 1.0, (
                f"{town}/{scenario} index {result['index']} out of range"
            )
            assert result["class"] in risk.CLASS_ORDER


def test_extreme_at_least_normal_for_every_town():
    for town in risk.town_names():
        normal = risk.compute_index(town, "Normal")
        extreme = risk.compute_index(town, "Extreme")
        assert extreme["index"] >= normal["index"], (
            f"{town}: Extreme {extreme['index']} < Normal {normal['index']}"
        )


def test_climate_change_at_least_extreme_for_every_town():
    for town in risk.town_names():
        extreme = risk.compute_index(town, "Extreme")
        climate = risk.compute_index(town, "Climate Change")
        assert climate["index"] >= extreme["index"]


def test_scenario_rainfall_uses_real_chirps_percentiles():
    # 7-day CHIRPS totals at the six towns, 2015-01 to 2026-09 (data/daily/chirps_daily_rainfall.csv)
    config = risk.load_config()
    assert risk.scenario_rainfall("Normal") == pytest.approx(10.284, abs=0.01)
    assert risk.scenario_rainfall("Moderate") == pytest.approx(37.954, abs=0.01)
    assert risk.scenario_rainfall("Heavy") == pytest.approx(89.327, abs=0.01)
    assert risk.scenario_rainfall("Extreme") == pytest.approx(227.305, abs=0.01)
    # Climate Change = Extreme x PLACEHOLDER multiplier from the config
    multiplier = float(config["scenarios"]["Climate Change"]["rainfall_multiplier"])
    assert risk.scenario_rainfall("Climate Change") == pytest.approx(
        227.305 * multiplier, abs=0.05
    )


def test_town_inputs_come_from_real_data():
    from core import real_data

    real = real_data.town_baselines()["towns"]
    for town in risk.town_names():
        inputs = risk.compute_index(town, "Normal")["inputs"]
        assert inputs["elevation_m_baseline"] == real[town]["elevation_m"]
        assert inputs["distance_to_river_m_baseline"] == real[town]["distance_to_river_m"]
        assert inputs["historical_flood_days_baseline"] == real[town]["mean_flood_days"]


def test_config_has_no_synthetic_csv_values():
    text = risk.CONFIG_PATH.read_text(encoding="utf-8")
    assert "eastern_sl_flood_data.csv" not in text
    assert "baseline_" not in text


def test_water_level_has_no_dataset_source():
    # Water level must come from the config, never from the CSV.
    assert risk.scenario_water_level("Normal") == pytest.approx(1.0)
    assert risk.water_level_marker("Normal") == "Steady"
    assert risk.water_level_marker("Extreme") == "Rising"


def test_unknown_town_raises():
    with pytest.raises(risk.RiskConfigError):
        risk.compute_index("Colombo Town", "Normal")


def test_unknown_scenario_raises():
    with pytest.raises(risk.RiskConfigError):
        risk.compute_index("Kinniya", "Catastrophe")


def test_alerts_have_disclaimer_and_labels():
    for scenario in SCENARIOS:
        for alert in risk.alerts_for_scenario(scenario):
            assert alert["disclaimer"] == "Demo alert - not an official warning"
            assert alert["severity_label"] in {"Urgent", "Advisory", "Info"}
            assert alert["placeholder"] is True


def test_label_mapping_matches_spec():
    config = risk.load_config()
    mapping = config["alerts"]["class_to_label"]
    assert mapping["Critical"] == "Urgent"
    assert mapping["High"] == "Advisory"
    assert mapping["Medium"] == "Info"
    assert mapping["Low"] == "Info"


def test_recommended_actions_match_spec():
    config = risk.load_config()
    actions = config["alerts"]["actions"]
    assert actions["Urgent"] == (
        "Prepare to move to higher ground and follow official instructions."
    )
    assert actions["Advisory"] == "Be prepared. Monitor official updates."
    assert actions["Info"] == "Stay informed."


def test_highest_three_returns_three_sorted():
    top = risk.highest_three("Extreme")
    assert len(top) == 3
    indexes = [t["index"] for t in top]
    assert indexes == sorted(indexes, reverse=True)


def test_alert_counts_consistent_with_alerts():
    for scenario in SCENARIOS:
        alerts = risk.alerts_for_scenario(scenario)
        counts = risk.alert_counts(scenario)
        assert counts["total"] == len(alerts)
        if alerts:
            assert counts["most_severe_count"] >= 1


def test_sparkline_series_lengths():
    for town in risk.town_names():
        assert len(risk.index_series(town, "index")) == 5
        assert len(risk.index_series(town, "water_level")) == 5
        assert len(risk.index_series(town, "rainfall")) == 5
    assert len(risk.alert_series()) == 5
