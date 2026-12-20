"""Cross-checks of the REAL dataset files the website reads.

Every file is produced by scripts/real_data/ and scripts/train_real_severity.py
(GitHub Action "Real data pipeline"). These tests make sure the files agree
with each other, so the website never shows numbers that contradict the data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from core import real_data, risk_index

DISTRICTS = {"Ampara", "Batticaloa", "Trincomalee"}


@pytest.fixture(scope="module")
def summary():
    return real_data.dataset_summary()


@pytest.fixture(scope="module")
def training():
    return pd.read_csv(real_data.REAL / "eastern_sl_real_training.csv", low_memory=False)


@pytest.fixture(scope="module")
def profiles():
    return real_data.profiles()


@pytest.fixture(scope="module")
def gn_ids():
    geo = json.loads((real_data.REAL / "gn_divisions.geojson").read_text(encoding="utf-8"))
    return {f["properties"]["gn_id"] for f in geo["features"]}


# ------------------------------------------------------------------ summary
def test_summary_counts_add_up(summary):
    assert sum(summary["class_counts_all_cells"].values()) == summary["cells"]
    assert sum(summary["training_class_counts"].values()) == summary["training_rows"]
    assert set(summary["class_counts_all_cells"]) == {"Low", "Medium", "High"}
    assert all(v > 0 for v in summary["class_counts_all_cells"].values())
    assert summary["medium_high_cutoff_flood_days"] >= 1


# ----------------------------------------------------------------- training
def test_training_rows_match_summary(training, summary):
    assert len(training) == summary["training_rows"]
    assert training["severity"].value_counts().to_dict() == summary["training_class_counts"]
    for factor in summary["factors"]:
        assert factor in training.columns, factor


def test_training_has_no_synthetic_columns(training):
    for column in ("is_synthetic", "record_id", "flood_risk_score", "inundation_area_sqm"):
        assert column not in training.columns


def test_severity_follows_the_labelling_rule(training, summary):
    k = summary["medium_high_cutoff_flood_days"]
    days = training["flood_days"]
    expected = np.select([days == 0, days <= k], ["Low", "Medium"], "High")
    assert (training["severity"].to_numpy() == expected).all()
    assert (training["ever_flooded"] == (days > 0).astype(int)).all()


def test_training_rows_were_observed_enough(training, summary):
    assert (training["gfm_observations"] >= summary["min_observations"]).all()
    assert (training["flood_days"] <= training["gfm_observations"]).all()


def test_training_rows_are_inside_the_study_area(training, gn_ids):
    assert set(training["district"]) == DISTRICTS
    assert training["latitude"].between(6.5, 9.2).all()
    assert training["longitude"].between(80.5, 82.2).all()
    assert set(training.loc[training["gn_id"] > 0, "gn_id"]) <= gn_ids


def test_factor_values_are_physically_plausible(training):
    checks = {
        "elevation_m": (-20, 2600), "slope_deg": (0, 90), "built_up_pct": (0, 100),
        "cropland_pct": (0, 100), "ndvi": (-1, 1), "ndwi": (-1, 1), "clay_pct": (0, 100),
        "rain_mean_annual_mm": (300, 5000), "distance_to_river_m": (0, 100_000),
        "population_density_per_km2": (0, 100_000),
    }
    for column, (low, high) in checks.items():
        values = training[column].dropna()
        assert len(values) > 0.9 * len(training), f"{column} is mostly missing"
        assert values.between(low, high).all(), f"{column} outside {low}..{high}"


# ----------------------------------------------------------------- profiles
def test_profiles_are_consistent(profiles, summary, gn_ids):
    assert profiles["gn_id"].is_unique
    assert set(profiles["gn_id"]) <= gn_ids
    assert set(profiles["district"]) == DISTRICTS
    assert profiles["cells"].sum() <= summary["cells"]
    for kind in ("observed", "predicted"):
        shares = profiles[[f"{kind}_low", f"{kind}_medium", f"{kind}_high"]]
        assert shares.min().min() >= 0 and shares.max().max() <= 1
        assert np.allclose(shares.sum(axis=1), 1, atol=1e-3)
    # "ever flooded" and "not Low" are the same thing
    assert np.allclose(profiles["flooded_share"], 1 - profiles["observed_low"], atol=1e-3)
    assert profiles["p_flood"].between(0, 1).all() and profiles["p_high"].between(0, 1).all()
    assert (profiles["max_flood_days"] >= profiles["mean_flood_days"] - 1e-6).all()


def test_map_carries_the_same_values_as_the_profiles(profiles):
    geo = json.loads(real_data.gn_map_path().read_text(encoding="utf-8"))
    props = {f["properties"]["gn_id"]: f["properties"] for f in geo["features"]}
    assert set(profiles["gn_id"]) <= set(props)
    for _, row in profiles.sample(min(50, len(profiles)), random_state=1).iterrows():
        p = props[row["gn_id"]]
        assert p["name"] == row["name"]
        assert p["flooded_share"] == pytest.approx(row["flooded_share"], abs=1e-4)
        assert p["p_flood"] == pytest.approx(row["p_flood"], abs=1e-4)


# -------------------------------------------------------------- flood events
def test_flood_events_are_valid(gn_ids):
    events = real_data.flood_events()
    assert set(events["gn_id"]) <= gn_ids
    dates = pd.to_datetime(events["date"])
    assert dates.min() >= pd.Timestamp("2015-01-01")
    scenes = pd.read_csv(real_data.REAL / "gfm_scene_log.csv")
    assert dates.max() <= pd.to_datetime(scenes["dt"].str[:10]).max()
    assert (events["flooded_km2"] > 0).all()
    assert not events.duplicated(["date", "gn_id"]).any()


def test_january_2024_flood_is_in_the_record():
    events = real_data.flood_events()
    jan = events[events["date"].str.startswith("2024-01")]
    assert jan["flooded_km2"].sum() > 0, "the January 2024 Eastern Province flood is missing"


def test_most_flooding_falls_in_the_north_east_monsoon():
    events = real_data.flood_events()
    month = pd.to_datetime(events["date"]).dt.month
    wet = events.loc[month.isin([10, 11, 12, 1, 2]), "flooded_km2"].sum()
    assert wet > 0.5 * events["flooded_km2"].sum()


def test_almost_every_satellite_scene_was_processed():
    log = pd.read_csv(real_data.REAL / "gfm_scene_log.csv")
    failed = log["error"].notna().sum() if "error" in log else 0
    assert len(log) >= 3000
    assert failed <= 0.05 * len(log), f"{failed} of {len(log)} scenes failed"


# ---------------------------------------------------------------- towns
def test_town_baselines_cover_the_dashboard_towns(gn_ids):
    towns = real_data.town_baselines()["towns"]
    assert set(towns) == set(risk_index.town_names())
    for name, t in towns.items():
        assert t["cells"] > 0, name
        assert -20 < t["elevation_m"] < 2600, name
        assert t["distance_to_river_m"] >= 0, name
        assert t["mean_flood_days"] >= 0, name
        assert t["gn_id"] in gn_ids, f"{name} is not inside any GN division"


# ---------------------------------------------------------------- metrics
def test_metrics_match_the_model_comparison():
    m = real_data.metrics()
    table = pd.read_csv(real_data.RESULTS / "model_comparison.csv")
    assert set(table["model"]) == set(m["test_results"])
    for _, row in table.iterrows():
        assert row["f1_macro"] == pytest.approx(m["test_results"][row["model"]]["f1_macro"])
    best = m["best_model_by_macro_f1"]
    assert m["test_results"][best]["f1_macro"] == table["f1_macro"].max()
    for r in m["test_results"].values():
        assert sum(map(sum, r["confusion_matrix"])) == m["validation"]["test_rows"]
