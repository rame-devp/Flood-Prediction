"""Phase 2 checks: every API endpoint, including bad input."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from core import real_data

NOTICE = (
    "Research prototype built on real satellite flood records (Copernicus GFM, 2015-2026). "
    "Not for real emergency decisions."
)


@pytest.fixture(scope="session")
def client():
    return TestClient(create_app())


# ------------------------------------------------------------------ config
def test_config_endpoint(client):
    response = client.get("/api/config")
    assert response.status_code == 200
    body = response.json()
    assert body["notice"] == NOTICE
    assert body["locations"] == [
        "Batticaloa Town",
        "Kattankudy",
        "Ampara Town",
        "Kalmunai",
        "Trincomalee Town",
        "Kinniya",
    ]
    assert body["scenarios"] == [
        "Normal",
        "Moderate",
        "Heavy",
        "Extreme",
        "Climate Change",
    ]
    assert body["placeholder"] is True


def test_config_has_no_synthetic_feature_bounds(client):
    body = client.get("/api/config").json()
    assert "feature_bounds" not in body
    assert "Copernicus" in body["data_sources"]


# --------------------------------------------------------------- dashboard
def test_dashboard_ok(client):
    response = client.get(
        "/api/dashboard",
        params={"location": "Batticaloa Town", "scenario": "Extreme"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["location"] == "Batticaloa Town"
    assert body["scenario"] == "Extreme"
    assert body["notice"] == NOTICE
    assert 0.0 <= body["risk_index"]["score"] <= 1.0
    assert body["risk_index"]["class"] in {"Low", "Medium", "High", "Critical"}
    assert body["water_level"]["marker"] in {"Rising", "Steady"}
    assert len(body["towns"]) == 6
    assert len(body["alerts"]["cards"]) == 3
    assert len(body["sparklines"]["risk_index"]) == 5


def test_dashboard_alert_cards_carry_disclaimer(client):
    body = client.get(
        "/api/dashboard",
        params={"location": "Kinniya", "scenario": "Heavy"},
    ).json()
    for card in body["alerts"]["cards"]:
        assert card["disclaimer"] == "Demo alert - not an official warning"
        assert "Demo" in card["timestamp"]
        assert card["severity_label"] in {"Urgent", "Advisory", "Info"}
        assert card["placeholder"] is True


def test_dashboard_flags_placeholders(client):
    body = client.get(
        "/api/dashboard",
        params={"location": "Kalmunai", "scenario": "Normal"},
    ).json()
    assert body["risk_index"]["placeholder"] is True
    assert body["water_level"]["placeholder"] is True
    assert body["alerts"]["placeholder"] is True
    # rainfall comes from real CHIRPS percentiles - not a placeholder
    assert body["rainfall"]["placeholder"] is False


def test_dashboard_unknown_location_is_clear(client):
    response = client.get(
        "/api/dashboard",
        params={"location": "Colombo", "scenario": "Normal"},
    )
    assert response.status_code == 400
    assert "Unknown location" in response.json()["detail"]
    assert "Batticaloa Town" in response.json()["detail"]


def test_dashboard_unknown_scenario_is_clear(client):
    response = client.get(
        "/api/dashboard",
        params={"location": "Kinniya", "scenario": "Apocalypse"},
    )
    assert response.status_code == 400
    assert "Unknown scenario" in response.json()["detail"]
    assert "Climate Change" in response.json()["detail"]


def test_dashboard_missing_params_rejected(client):
    response = client.get("/api/dashboard", params={"location": "Kinniya"})
    assert response.status_code == 422


def test_dashboard_has_no_live_or_realtime_wording(client):
    body = client.get(
        "/api/dashboard",
        params={"location": "Kattankudy", "scenario": "Moderate"},
    ).json()
    serialised = str(body).lower()
    for banned in ("real-time", "realtime", "live feed", "live data", "live sensor",
                   "official warning:"):
        assert banned not in serialised, f"found banned wording: {banned}"
    # "official warning" may only ever appear negated
    assert serialised.count("official warning") == serialised.count(
        "not an official warning"
    ), "every 'official warning' mention must be the negated disclaimer"


def test_dashboard_rainfall_is_real_chirps(client):
    body = client.get(
        "/api/dashboard", params={"location": "Kalmunai", "scenario": "Extreme"}
    ).json()
    assert body["rainfall"]["value_mm_7d"] == pytest.approx(227.305, abs=0.01)
    assert "CHIRPS" in body["rainfall"]["note"]
    assert "eastern_sl_flood_data" not in str(body)


# ------------------------------------------------------------ removed routes
@pytest.mark.parametrize("method,path", [
    ("post", "/api/predict"),
    ("post", "/api/predict/current/Ampara%20Town"),
    ("get", "/api/presets"),
    ("get", "/api/spatial-eval"),
])
def test_synthetic_model_routes_are_gone(client, method, path):
    assert getattr(client, method)(path).status_code in (404, 405)


# ------------------------------------------------------------------ places
def test_places_lists_every_profiled_gn_division(client):
    body = client.get("/api/places").json()
    places = body["places"]
    assert len(places) == len(real_data.profiles())
    assert {p["district"] for p in places} == {"Ampara", "Batticaloa", "Trincomalee"}
    assert len({p["gn_id"] for p in places}) == len(places)
    assert body["notice"] == NOTICE


def test_place_profile_matches_the_data_files(client):
    profiles = real_data.profiles()
    row = profiles.sort_values("mean_flood_days").iloc[-1]  # the most-flooded division
    body = client.get(f"/api/places/{int(row['gn_id'])}").json()
    assert body["name"] == row["name"]
    assert body["mean_flood_days"] == pytest.approx(row["mean_flood_days"])
    assert body["p_flood"] == pytest.approx(row["p_flood"])
    for kind in ("observed", "predicted"):
        total = body[f"{kind}_low"] + body[f"{kind}_medium"] + body[f"{kind}_high"]
        assert total == pytest.approx(1, abs=1e-3)
    events = real_data.flood_events()
    assert body["flood_dates_total"] == int((events["gn_id"] == row["gn_id"]).sum())
    assert body["flood_dates_total"] > 0
    km2 = [d["flooded_km2"] for d in body["flood_dates"]]
    assert km2 == sorted(km2, reverse=True)


def test_unknown_place_is_clear(client):
    response = client.get("/api/places/999999")
    assert response.status_code == 404
    assert "No GN division" in response.json()["detail"]
    assert client.get("/api/places/not-a-number").status_code == 422


def test_hazard_map_is_wgs84_geojson_for_the_study_area(client):
    response = client.get("/api/hazard-map")
    assert response.status_code == 200
    geo = response.json()
    assert geo["type"] == "FeatureCollection"
    ids = {f["properties"]["gn_id"] for f in geo["features"]}
    assert set(real_data.profiles()["gn_id"]) <= ids

    def coords(geometry):
        stack = [geometry["coordinates"]]
        while stack:
            item = stack.pop()
            if isinstance(item[0], (int, float)):
                yield item
            else:
                stack.extend(item)

    for feature in geo["features"][:50]:
        for lon, lat in coords(feature["geometry"]):
            assert 80.5 < lon < 82.2 and 6.5 < lat < 9.2, (lon, lat)


# ----------------------------------------------------------------- metrics
def test_metrics_endpoint_reports_real_models(client):
    body = client.get("/api/metrics").json()
    assert body["notice"] == NOTICE
    assert body["labels_synthetic"] is False
    assert body["class_names"] == ["Low", "Medium", "High"]
    names = {m["model"] for m in body["models"]}
    assert {"Logistic Regression", "Random Forest", "LightGBM", "XGBoost", "ANN"} == names
    best = body["best_model"]
    assert best in names
    assert max(m["f1_macro"] for m in body["models"]) == body["best_model_results"]["f1_macro"]
    matrix = body["best_model_results"]["confusion_matrix"]
    assert len(matrix) == 3 and all(len(r) == 3 for r in matrix)
    assert sum(map(sum, matrix)) == body["validation"]["test_rows"]
    assert set(body["leave_one_district_out"]) == {"Ampara", "Batticaloa", "Trincomalee"}


# -------------------------------------------------------- feature importance
def test_feature_importance_uses_real_factors(client):
    body = client.get("/api/feature-importance").json()
    factors = [entry["feature"] for entry in body["factors"]]
    assert "elevation_m" in factors and "rain_nem_mean_mm" in factors
    for leaked in ("flood_days", "severity", "gfm_observations", "water_pct"):
        assert leaked not in factors
    values = [entry["importance"] for entry in body["factors"]]
    assert values == sorted(values, reverse=True)


# ---------------------------------------------------------- district summary
def test_district_summary_endpoint(client):
    body = client.get("/api/district-summary").json()
    districts = body["districts"]
    assert set(districts) == {"Ampara", "Batticaloa", "Trincomalee"}
    assert sum(v["gn_divisions"] for v in districts.values()) == len(real_data.profiles())
    for values in districts.values():
        assert 0 <= values["flooded_share"] <= 1
        assert 0 < values["mean_distance_to_hospital_km"] < 100
    assert body["placeholder"] is False


# ----------------------------------------------------------------- shelters
def test_shelters_endpoint_default(client):
    body = client.get("/api/shelters").json()
    assert body["placeholder"] is True
    assert body["note"] == (
        "Replace with Disaster Management Centre verified shelters"
    )
    assert len(body["shelters"]) == 3
    for shelter in body["shelters"]:
        assert shelter["badge"] == "Placeholder"
        assert shelter["is_placeholder"] is True
        assert shelter["address"] is None
        assert shelter["phone"] is None
        assert shelter["get_directions_enabled"] is False
        assert shelter["view_alternative_enabled"] is False
        assert shelter["disabled_tooltip"]


def test_shelters_distances_sorted_and_computed(client):
    body = client.get("/api/shelters", params={"location": "Kattankudy"}).json()
    distances = [s["distance_km"] for s in body["shelters"]]
    assert distances == sorted(distances)
    for shelter in body["shelters"]:
        assert shelter["distance_km"] >= 0
        assert shelter["distance_from_town"] == "Kattankudy"
        assert shelter["distance_is_placeholder"] is True


def test_shelters_no_invented_phone_or_address(client):
    body = client.get("/api/shelters").json()
    serialised = str(body).lower()
    for banned in ("+94", "http://", "https://"):
        assert banned not in serialised
    # whole words only: the source name "OpenStreetMap" is allowed
    assert not re.search(r"\b(street|road)\b", serialised)


def test_shelters_unknown_location(client):
    response = client.get("/api/shelters", params={"location": "Nonsense"})
    assert response.status_code == 400
    assert "Unknown location" in response.json()["detail"]


def test_shelters_include_real_district_average(client):
    body = client.get("/api/shelters").json()
    summary = body["district_summary"]
    expected = real_data.district_summary()["Batticaloa"]["mean_distance_to_hospital_km"]
    assert summary["Batticaloa"]["nearest_hospital_km_mean"] == expected
    assert summary["Batticaloa"]["placeholder"] is False
    assert "OpenStreetMap" in summary["Batticaloa"]["source"]


def test_shelter_zero_distance_is_explained(client):
    body = client.get("/api/shelters", params={"location": "Trincomalee Town"}).json()
    nearest = body["shelters"][0]
    if nearest["distance_km"] == 0.0:
        assert nearest["distance_note"] and "placeholder" in nearest["distance_note"]


# ------------------------------------------------------------- methodology
def test_methodology_endpoint(client):
    body = client.get("/api/methodology").json()
    assert body["notice"] == NOTICE
    assert body["metrics"]["labels_synthetic"] is False
    scripts = [step["script"] for step in body["pipeline"]]
    assert "scripts/train_real_severity.py" in scripts
    assert "scripts/real_data/s01_gfm_flood.py" in scripts
    assert not any(s.startswith("step") for s in scripts)  # the old synthetic step scripts
    assert body["dataset"]["gn_divisions"] == real_data.dataset_summary()["gn_divisions"]
    assert len(body["data_sources"]) >= 9
    assert len(body["planned_work"]) == 3


def test_methodology_references_present(client):
    body = client.get("/api/methodology").json()
    citations = " ".join(ref["citation"] for ref in body["references"])
    for name in ("Kurugama", "Copernicus", "Lundberg", "Ke"):
        assert name in citations
    assert "no claim is made that our model performs better" in body["references"][0]["note"]


def test_methodology_lists_result_pngs(client):
    body = client.get("/api/methodology").json()
    assert "shap_importance.png" in body["result_images"]


def test_methodology_limits_cover_the_real_data(client):
    text = " ".join(client.get("/api/methodology").json()["limitations"]).lower()
    for expected in ("6-12 days", "frequency", "surface model", "placeholder", "early-warning"):
        assert expected in text, f"missing limitation: {expected}"
    assert "synthetic" not in text


def test_no_response_mentions_the_synthetic_csv(client):
    for path in ("/api/config", "/api/metrics", "/api/methodology", "/api/district-summary",
                 "/api/research-summary", "/api/shelters"):
        text = client.get(path).text
        assert "eastern_sl_flood_data" not in text, path
        assert "using synthetic data" not in text, path


# ------------------------------------------------------- static + SPA routes
def test_result_image_served(client):
    response = client.get("/static/shap_importance.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"


def test_result_image_whitelist_blocks_other_files(client):
    # CSVs, source code and the model artefact must never be served.
    for path in (
        "/static/eastern_sl_flood_data.csv",
        "/static/sri_lanka_flood_risk_dataset_25000.csv",
        "/static/model.joblib",
        "/static/step1_inspect_dataset.py",
    ):
        assert client.get(path).status_code == 404, path


def test_spa_fallback_serves_index_html(client):
    from core.data import PROJECT_ROOT

    if not (PROJECT_ROOT / "frontend" / "dist" / "index.html").exists():
        pytest.skip("frontend not built (npm run build)")
    response = client.get("/predict")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<div id="root">' in response.text


def test_current_conditions_unknown_location(client):
    response = client.get("/api/current-conditions/Colombo")
    assert response.status_code == 400


def test_current_conditions_failure(client, monkeypatch):
    import backend.weather as weather

    def fail(location):
        raise weather.WeatherError(502, "upstream failed")

    monkeypatch.setattr(weather, "fetch_current_conditions", fail)
    response = client.get("/api/current-conditions/Ampara%20Town")
    assert response.status_code == 502


def test_current_conditions_success(client, monkeypatch):
    import backend.weather as weather

    monkeypatch.setattr(
        weather,
        "fetch_current_conditions",
        lambda location: {
            "location": location,
            "district": "Ampara",
            "latitude": 7.2975,
            "longitude": 81.682,
            "observation_time_local": "2026-10-17T12:00",
            "current_rainfall_mm": 2.5,
            "rainfall_7d_mm": 150.0,
            "rainfall_30d_mm": 300.0,
            "monthly_rainfall_note": "Rolling 30-day proxy.",
            "current_scenario": "Heavy",
            "river_discharge_m3s": 12.3,
            "source": "Open-Meteo (weather + GloFAS flood forecast)",
            "note": (
                "Current rainfall and 7-day total classified against the scenario "
                "rainfall thresholds (p50/p75/p90/p99) for context only. "
                "Forecast, not an official flood warning. Not an emergency feed."
            ),
            "placeholder": False,
        },
    )
    response = client.get("/api/current-conditions/Ampara%20Town")
    assert response.status_code == 200
    body = response.json()
    assert body["location"] == "Ampara Town"
    assert body["current_rainfall_mm"] == 2.5
    assert body["rainfall_7d_mm"] == 150.0
    assert body["rainfall_30d_mm"] == 300.0
    assert body["current_scenario"] == "Heavy"
    assert body["river_discharge_m3s"] == 12.3
    assert body["placeholder"] is False


def test_chirps_forecast_endpoint_returns_isolated_forecast(client, monkeypatch):
    from core import chirps_forecast

    monkeypatch.setattr(
        chirps_forecast,
        "forecast_for_location",
        lambda location: {
            "location": location,
            "forecast_month": "2026-01",
            "last_observed_month": "2025-12",
            "forecast_rainfall_mm": 121.5,
            "archive_stale": True,
            "active_flood_model_uses_chirps": False,
        },
    )

    response = client.get("/api/chirps-forecast/Batticaloa%20Town")

    assert response.status_code == 200
    assert response.json()["forecast_month"] == "2026-01"
    assert response.json()["archive_stale"] is True
    assert response.json()["active_flood_model_uses_chirps"] is False


def test_chirps_forecast_endpoint_reports_untrained_model(client, monkeypatch):
    from core import chirps_forecast

    def missing(location):
        raise FileNotFoundError("Run the training script first.")

    monkeypatch.setattr(chirps_forecast, "forecast_for_location", missing)

    response = client.get("/api/chirps-forecast/Kinniya")

    assert response.status_code == 503
    assert "training script" in response.json()["detail"]


def test_chirps_forecast_endpoint_rejects_unknown_location(client, monkeypatch):
    from core import chirps_forecast

    def unknown(location):
        raise ValueError(f"Unknown CHIRPS forecast location {location!r}.")

    monkeypatch.setattr(chirps_forecast, "forecast_for_location", unknown)

    response = client.get("/api/chirps-forecast/Colombo")

    assert response.status_code == 400
    assert "Unknown CHIRPS forecast location" in response.json()["detail"]


def test_risk_matrix_endpoint(client):
    response = client.get("/api/risk-matrix")
    assert response.status_code == 200
    body = response.json()
    assert body["placeholder"] is True
    records = body["records"]
    assert len(records) == 30
    assert set(records[0]) == {"location", "scenario", "risk_index", "risk_level"}
    assert len({r["location"] for r in records}) == 6
    assert len({r["scenario"] for r in records}) == 5
    assert all(0 <= r["risk_index"] <= 1 for r in records)


def test_spa_fallback_does_not_shadow_api(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404


# ------------------------------------------------------- storm gate data
def test_flood_story_returns_real_january_2024_data(client):
    response = client.get("/api/flood-story")
    if response.status_code == 503:
        pytest.skip("temporal experiment not trained")
    body = response.json()
    assert body["site"] == "Batticaloa Town"
    assert body["days"][0]["date"] == "2024-01-01"
    assert body["wettest_day"]["rain_mm"] >= max(d["rain_mm"] for d in body["days"])
    assert body["peak_flow_day"]["flow_m3s"] > 0
    assert "discharge_m3s|Bi-LSTM" in body["nse_by_lead_day"]


def test_research_summary_lists_real_models(client):
    body = client.get("/api/research-summary").json()
    names = {m["model"] for m in body["severity_models"]}
    assert {"LightGBM", "XGBoost", "ANN"} <= names
    assert "Hybrid meta-model" not in names  # the hybrid was trained on synthetic labels
    assert body["labels_synthetic"] is False
    assert body["best_severity_model"] in names
