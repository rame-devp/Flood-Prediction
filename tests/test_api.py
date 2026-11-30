"""Phase 2 checks: every API endpoint, including bad input."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from core import data as data_layer

NOTICE = "Research prototype using synthetic data. Not for real emergency decisions."


@pytest.fixture(scope="session")
def client():
    # Train once for the whole session (conftest trains on first use).
    from core import model as model_layer

    model_layer.train(save=True)
    return TestClient(create_app())


def valid_payload() -> dict:
    return data_layer.preset_examples()[0]["inputs"]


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


def test_config_lists_rainfall_feature_bounds(client):
    bounds = client.get("/api/config").json()["feature_bounds"]
    numeric = set(bounds["numeric"].keys())
    categorical = set(bounds["categorical"].keys())
    assert numeric | categorical == set(data_layer.RAINFALL_FEATURES)
    assert categorical == set()


def test_config_never_returns_leakage_columns(client):
    bounds = client.get("/api/config").json()["feature_bounds"]
    everything = set(bounds["numeric"]) | set(bounds["categorical"])
    for column in data_layer.LEAKAGE_COLUMNS:
        assert column not in everything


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
    # rainfall comes from the CSV percentiles - not a placeholder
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


# ----------------------------------------------------------------- predict
def test_predict_ok(client):
    response = client.post("/api/predict", json=valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["predicted_class"] in {"Yes", "No"}
    assert "recall" in body["recall_warning"].lower()


def test_predict_three_real_rows(client):
    for preset in data_layer.preset_examples():
        response = client.post("/api/predict", json=preset["inputs"])
        assert response.status_code == 200, preset["label"]
        assert 0.0 <= response.json()["probability"] <= 1.0


def test_predict_rainfall_only_accepted(client):
    payload = valid_payload()
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["unseen_categories"] == []


def test_predict_missing_field_rejected(client):
    payload = valid_payload()
    del payload["rainfall_7d_mm"]
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_wrong_type_rejected(client):
    payload = valid_payload()
    payload["rainfall_7d_mm"] = "very high"
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_rainfall_rejected(client):
    payload = valid_payload()
    payload["rainfall_7d_mm"] = -5
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_out_of_range_rainfall_rejected(client):
    payload = valid_payload()
    payload["monthly_rainfall_mm"] = -5
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_extra_field_rejected(client):
    payload = valid_payload()
    payload["flood_risk_score"] = 99  # leakage column must not be accepted
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_empty_body_rejected(client):
    response = client.post("/api/predict", json={})
    assert response.status_code == 422


def test_predict_error_messages_are_readable(client):
    response = client.post("/api/predict", json={"rainfall_7d_mm": "high"})
    detail = response.json()["detail"]
    assert isinstance(detail, list)  # pydantic error list
    assert any("rainfall_7d_mm" in str(item) for item in detail)


# ----------------------------------------------------------------- metrics
def test_metrics_endpoint(client):
    body = client.get("/api/metrics").json()
    assert body["notice"] == NOTICE
    metrics = body["metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "auc", "kappa"):
        assert key in metrics
    assert metrics["confusion_matrix"] == [[790, 34], [53, 30]]
    assert "within_tolerance_of_reference" in body
    assert body["class_balance"] == {"No": 2745, "Yes": 277}


def test_metrics_explains_low_recall(client):
    body = client.get("/api/metrics").json()
    assert "many real flood cases" in body["recall_warning"]


def test_metrics_states_no_medium_severity(client):
    body = client.get("/api/metrics").json()
    assert body["severity_counts"] == {"Low": 2745, "Medium": 0, "High": 277}
    assert "no Medium rows" in body["severity"]["note"]


def test_metrics_kurugama_shown_neutrally(client):
    body = client.get("/api/metrics").json()
    kurugama = body["kurugama_2024"]
    assert kurugama["f1"] == 0.907
    assert kurugama["auc"] == 0.970
    assert kurugama["kappa"] == 0.813
    assert "not directly comparable" in kurugama["note"]


# -------------------------------------------------------- feature importance
def test_feature_importance_endpoint(client):
    body = client.get("/api/feature-importance").json()
    factors = [entry["feature"] for entry in body["factors"]]
    assert sorted(factors) == sorted(data_layer.RAINFALL_FEATURES)
    values = [entry["importance"] for entry in body["factors"]]
    assert values == sorted(values, reverse=True)


# ---------------------------------------------------------- district summary
def test_district_summary_endpoint(client):
    body = client.get("/api/district-summary").json()
    districts = body["districts"]
    assert set(districts) == {"Ampara", "Batticaloa", "Trincomalee"}
    assert districts["Ampara"]["rows"] == 994
    assert districts["Batticaloa"]["rows"] == 1028
    assert districts["Trincomalee"]["rows"] == 1000
    for values in districts.values():
        assert 0 < values["nearest_evac_km_mean"] < 50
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
    for banned in ("+94", "http://", "https://", "street", "road "):
        assert banned not in serialised


def test_shelters_unknown_location(client):
    response = client.get("/api/shelters", params={"location": "Nonsense"})
    assert response.status_code == 400
    assert "Unknown location" in response.json()["detail"]


def test_shelters_include_real_district_average(client):
    body = client.get("/api/shelters").json()
    summary = body["district_summary"]
    assert summary["Batticaloa"]["nearest_evac_km_mean"] == pytest.approx(5.647, abs=0.001)
    assert summary["Batticaloa"]["placeholder"] is False


def test_shelter_zero_distance_is_explained(client):
    body = client.get("/api/shelters", params={"location": "Trincomalee Town"}).json()
    nearest = body["shelters"][0]
    if nearest["distance_km"] == 0.0:
        assert nearest["distance_note"] and "placeholder" in nearest["distance_note"]


# ----------------------------------------------------------------- presets
def test_presets_endpoint_returns_real_rows(client):
    body = client.get("/api/presets").json()
    presets = body["presets"]
    assert len(presets) == 3
    assert body["placeholder"] is False
    for preset in presets:
        assert len(preset["inputs"]) == 2
        assert preset["record_id"]
        assert preset["actual_flood_occurrence"] in {"Yes", "No"}
        # presets must not carry leakage columns
        for column in data_layer.LEAKAGE_COLUMNS:
            assert column not in preset["inputs"]


def test_presets_records_exist_in_csv(client):
    source = data_layer.load_eastern_data()
    for preset in client.get("/api/presets").json()["presets"]:
        assert (source["record_id"] == preset["record_id"]).any()


# ------------------------------------------------------------- methodology
def test_methodology_endpoint(client):
    body = client.get("/api/methodology").json()
    assert body["notice"] == NOTICE
    assert body["metrics"]["confusion_matrix"] == [[790, 34], [53, 30]]
    assert any("recall is 0.36" in item.lower() for item in body["limitations"])
    assert len(body["pipeline"]) == 10
    assert body["pipeline"][6]["script"] == "scripts/train_spatial_severity.py"
    assert body["pipeline"][7]["script"] == "scripts/train_temporal_lstm.py"
    assert body["pipeline"][8]["script"] == "scripts/train_hybrid_fusion.py"
    assert len(body["limitations"]) >= 6
    assert len(body["planned_work"]) == 3


def test_methodology_references_present(client):
    body = client.get("/api/methodology").json()
    citations = " ".join(ref["citation"] for ref in body["references"])
    assert "Kurugama" in citations
    assert "Lundberg" in citations
    assert "Ke" in citations
    kurugama = body["references"][0]
    assert kurugama["their_values"] == {"f1": 0.907, "auc": 0.970, "kappa": 0.813}
    assert "no claim is made that our model performs better" in kurugama["note"]


def test_methodology_lists_result_pngs(client):
    body = client.get("/api/methodology").json()
    assert "step4_eastern_confusion_matrix.png" in body["result_images"]
    assert "step9_eastern_shap_summary.png" in body["result_images"]


def test_methodology_limits_cover_all_brief_items(client):
    text = " ".join(client.get("/api/methodology").json()["limitations"]).lower()
    for expected in (
        "synthetic",
        "no medium rows",
        "recall",
        "temporal",
        "live feeds",
        "early-warning",
    ):
        assert expected in text, f"missing limitation: {expected}"


# ------------------------------------------------------- static + SPA routes
def test_result_image_served(client):
    response = client.get("/static/step4_eastern_confusion_matrix.png")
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


def test_predict_current_uses_observed_7_and_30_day_rainfall(client, monkeypatch):
    import backend.weather as weather
    from core import model as model_layer

    conditions = {
        "location": "Ampara Town",
        "observation_time_local": "2026-10-17T12:00",
        "current_rainfall_mm": 0.0,
        "rainfall_7d_mm": 42.0,
        "rainfall_30d_mm": 123.0,
        "monthly_rainfall_note": "Rolling 30-day proxy.",
        "source": "Open-Meteo",
    }
    captured = {}

    monkeypatch.setattr(weather, "fetch_current_conditions", lambda location: conditions)

    def predict_one(inputs):
        captured.update(inputs)
        return {
            "probability": 0.2,
            "predicted_class": "No",
            "predicted_label": "No flood",
            "threshold": 0.5,
            "unseen_categories": [],
            "missing_inputs": [],
            "recall_warning": "Recall is low.",
            "inputs_used": inputs,
        }

    monkeypatch.setattr(model_layer, "predict_one", predict_one)
    response = client.post("/api/predict/current/Ampara%20Town")

    assert response.status_code == 200
    assert captured == {"rainfall_7d_mm": 42.0, "monthly_rainfall_mm": 123.0}
    body = response.json()
    assert body["rainfall_30d_mm"] == 123.0
    assert body["current_rainfall_mm"] == 0.0
    assert body["notice"] == NOTICE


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


def test_research_summary_lists_all_models(client):
    response = client.get("/api/research-summary")
    if response.status_code == 503:
        pytest.skip("models not trained")
    body = response.json()
    names = {m["model"] for m in body["severity_models"]}
    assert {"LightGBM", "XGBoost", "ANN", "Hybrid meta-model"} <= names
    assert body["labels_synthetic"] is True
