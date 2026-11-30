"""FloodGuard FastAPI application.

Endpoints
---------
GET  /api/config            - locations, scenarios, notice text, metadata
GET  /api/dashboard         - everything the single-page dashboard shows
POST /api/predict           - LightGBM flood probability from two rainfall inputs
POST /api/predict/current   - Open-Meteo rainfall totals scored by LightGBM
GET  /api/chirps-forecast   - archived CHIRPS rainfall-only forecast and diagnostics
GET  /api/metrics           - test-set metrics + confusion matrix + ROC
GET  /api/feature-importance- split importance aggregated to 12 factors
GET  /api/district-summary  - real per-district CSV statistics
GET  /api/shelters          - placeholder shelters + computed distances
GET  /api/current-weather   - current rainfall (OpenWeather, optional, env key)
GET  /api/risk-matrix       - 6 towns x 5 scenarios risk index table
GET  /api/presets           - three real CSV rows for the /predict form
GET  /api/methodology       - metrics, pipeline, limits, references

Honesty rules enforced here:
  * every response carries the research-prototype notice
  * placeholder payloads are flagged with "placeholder": true
  * current observations are explicitly separated from synthetic-label model claims
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import schemas
from backend import weather
from core import data as data_layer
from core import chirps_forecast
from core import model as model_layer
from core import research_results
from core import risk_index as risk
from core import shelters as shelter_layer

NOTICE = "Research prototype using synthetic data. Not for real emergency decisions."
DASHBOARD_DISCLAIMER = (
    "Scenario-based demo. Values come from synthetic sample data, a team-heuristic "
    "risk index and risk_config.yaml - not from field sensors or official bulletins."
)
HERO_EYEBROW = "AI-powered flood hazard insights for Eastern Sri Lanka. A research prototype using synthetic data."

# The six demo towns (from risk_config.yaml, coordinates in the brief).
# Dataset coordinates are deliberately never exposed: they are synthetic
# and do not match real districts.


def create_app() -> FastAPI:
    app = FastAPI(
        title="FloodGuard API",
        description=(
            "Research prototype using synthetic data. Not for real "
            "emergency decisions."
        ),
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # demo project, local use only
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -----------------------------------------------------------------
    # /api/config
    # -----------------------------------------------------------------
    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        cfg = risk.load_config()
        bounds = data_layer.feature_bounds(data_layer.RAINFALL_FEATURES)
        return {
            "notice": NOTICE,
            "hero_eyebrow": HERO_EYEBROW,
            "brand": "FloodGuard",
            "project_title": (
                "AI-Based Flood Hazard Detection and Severity Classification "
                "in Eastern Sri Lanka: A Hybrid Spatial-Temporal Machine "
                "Learning and Deep Learning Framework"
            ),
            "team": "InnovateNexus",
            "locations": risk.town_names(),
            "scenarios": risk.SCENARIO_ORDER,
            "default_location": "Batticaloa Town",
            "default_scenario": "Normal",
            "districts": data_layer.EASTERN_DISTRICTS,
            "risk_classes": risk.CLASS_ORDER,
            "class_colors": {
                "Low": "#75DDDF",
                "Medium": "#8FC7E8",
                "High": "#E8A33D",
                "Critical": "#E5736A",
            },
            "alert_labels": cfg["alerts"]["class_to_label"],
            "alert_actions": cfg["alerts"]["actions"],
            "alert_disclaimer": cfg["alerts"]["disclaimer"],
            "water_level_note": (
                "Water level is a scenario input from risk_config.yaml. "
                "There is no water-level column in the dataset "
                "(PLACEHOLDER - team to confirm)."
            ),
            "risk_index_note": risk.HEURISTIC_NOTE,
            "feature_bounds": bounds,
            "severity_rule": data_layer.SEVERITY_BINS,
            "openmeteo_available": True,
            "placeholder": True,
        }

    # -----------------------------------------------------------------
    # /api/dashboard
    # -----------------------------------------------------------------
    @app.get("/api/dashboard")
    def get_dashboard(
        location: str = Query(..., min_length=1, description="one of the six towns"),
        scenario: str = Query(..., min_length=1, description="one of the five scenarios"),
    ) -> dict[str, Any]:
        if location not in risk.town_names():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown location {location!r}. "
                    f"Valid options: {', '.join(risk.town_names())}"
                ),
            )
        if scenario not in risk.SCENARIO_ORDER:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown scenario {scenario!r}. "
                    f"Valid options: {', '.join(risk.SCENARIO_ORDER)}"
                ),
            )

        index = risk.compute_index(location, scenario)
        normal_index = risk.compute_index(location, "Normal")
        counts = risk.alert_counts(scenario)

        town_cfg = risk.load_config()["towns"][location]
        water_m = risk.scenario_water_level(scenario)
        water_normal = risk.scenario_water_level("Normal")
        rainfall_mm = risk.scenario_rainfall(scenario)

        risk_trend = "Up" if index["index"] > normal_index["index"] else "Same"
        if index["index"] < normal_index["index"]:
            risk_trend = "Down"

        # Alert cards: three highest-index towns, timestamped as computed.
        computed_at = datetime.now(timezone.utc).astimezone()
        top_three = risk.highest_three(scenario)
        alert_cards = []
        for entry in top_three:
            alert_cards.append(
                {
                    "severity_label": entry["severity_label"],
                    "risk_class": entry["class"],
                    "location": entry["town"],
                    "district": entry["district"],
                    "index": entry["index"],
                    "timestamp": f"Demo - computed {computed_at.strftime('%Y-%m-%d %H:%M %Z')}",
                    "recommended_action": entry["recommended_action"],
                    "disclaimer": entry["disclaimer"],
                    "placeholder": True,
                }
            )

        # Map data: six towns with index, class and overlay radius.
        towns_payload = []
        for entry in risk.all_towns(scenario):
            cfg = risk.load_config()["towns"][entry["town"]]
            towns_payload.append(
                {
                    "name": entry["town"],
                    "district": entry["district"],
                    "latitude": float(cfg["latitude"]),
                    "longitude": float(cfg["longitude"]),
                    "index": entry["index"],
                    "class": entry["class"],
                    # circle radius in metres, follows the index (illustrative)
                    "overlay_radius_m": int(9000 + entry["index"] * 26000),
                }
            )

        shelters = shelter_layer.shelters_with_distance(
            location, float(town_cfg["latitude"]), float(town_cfg["longitude"])
        )

        sparkline_labels = risk.SCENARIO_ORDER
        sparklines = {
            "labels": sparkline_labels,
            "note": "across scenarios",
            "risk_index": risk.index_series(location, "index"),
            "water_level": risk.index_series(location, "water_level"),
            "rainfall": risk.index_series(location, "rainfall"),
            "alerts": risk.alert_series(),
        }

        return {
            "location": location,
            "scenario": scenario,
            "district": index["district"],
            "notice": NOTICE,
            "disclaimer": DASHBOARD_DISCLAIMER,
            "risk_index": {
                "class": index["class"],
                "score": index["index"],
                "normal_score": normal_index["index"],
                "trend_vs_normal": risk_trend,
                "trend_label": risk_trend,
                "factors": index["factors"],
                "weights": index["weights"],
                "note": risk.HEURISTIC_NOTE,
                "placeholder": True,
            },
            "water_level": {
                "value_m": water_m,
                "normal_m": water_normal,
                "marker": risk.water_level_marker(scenario),
                "scenario_max_m": max(
                    risk.scenario_water_level(s) for s in risk.SCENARIO_ORDER
                ),
                "note": (
                    "Scenario input from risk_config.yaml (placeholder). "
                    "No dataset source exists for water level."
                ),
                "placeholder": True,
            },
            "rainfall": {
                "value_mm_7d": rainfall_mm,
                "percentile_key": risk.load_config()["scenarios"][scenario][
                    "rainfall_percentile_key"
                ],
                "multiplier": risk.scenario_multiplier(scenario),
                "note": (
                    "Derived from rainfall_7d_mm percentiles of "
                    "eastern_sl_flood_data.csv (p50/p75/p90/p99); Climate "
                    "Change = Extreme x PLACEHOLDER multiplier."
                ),
                "placeholder": False,
            },
            "alerts": {
                "total": counts["total"],
                "most_severe_level": counts["most_severe_level"],
                "most_severe_count": counts["most_severe_count"],
                "cards": alert_cards,
                "towns_evaluated": len(risk.town_names()),
                "disclaimer": "Demo alert - not an official warning",
                "note": (
                    "Scenario-based demonstration generated by the team "
                    "risk index. Not an official warning."
                ),
                "placeholder": True,
            },
            "sparklines": sparklines,
            "towns": towns_payload,
            "shelters": shelters,
            "district_summary": shelter_layer.district_evac_averages(),
            "placeholder": True,
        }

    # -----------------------------------------------------------------
    # /api/predict
    # -----------------------------------------------------------------
    @app.post("/api/predict", response_model=schemas.PredictResponse)
    def post_predict(payload: schemas.PredictRequest) -> schemas.PredictResponse:
        try:
            result = model_layer.predict_one(payload.model_dump())
        except FileNotFoundError as exc:  # pragma: no cover - missing data
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Could not score these inputs: {exc}",
            ) from exc
        return schemas.PredictResponse(**result)

    # -----------------------------------------------------------------
    # /api/current-conditions/{location}  (Open-Meteo, no API key)
    # -----------------------------------------------------------------
    # Current weather-model rainfall + forecast river discharge for one of the
    # six towns. Context data only - NOT an official flood warning.
    @app.get("/api/current-conditions/{location}")
    def get_current_conditions(location: str) -> dict[str, Any]:
        try:
            return weather.fetch_current_conditions(location)
        except weather.WeatherError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/predict/current/{location}")
    def predict_from_current_rainfall(location: str) -> dict[str, Any]:
        try:
            conditions = weather.fetch_current_conditions(location)
            result = model_layer.predict_one(
                {
                    "rainfall_7d_mm": conditions["rainfall_7d_mm"],
                    "monthly_rainfall_mm": conditions["rainfall_30d_mm"],
                }
            )
        except weather.WeatherError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Could not prepare current rainfall inputs: {exc}",
            ) from exc
        return {
            **result,
            "location": location,
            "observation_time_local": conditions["observation_time_local"],
            "current_rainfall_mm": conditions["current_rainfall_mm"],
            "rainfall_7d_mm": conditions["rainfall_7d_mm"],
            "rainfall_30d_mm": conditions["rainfall_30d_mm"],
            "rainfall_source": conditions["source"],
            "rainfall_note": conditions["monthly_rainfall_note"],
            "notice": NOTICE,
        }

    @app.get("/api/chirps-forecast/{location}")
    def get_chirps_forecast(location: str) -> dict[str, Any]:
        try:
            return chirps_forecast.forecast_for_location(location)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -----------------------------------------------------------------
    # /api/risk-matrix  (6 towns x 5 scenarios)
    # -----------------------------------------------------------------
    @app.get("/api/risk-matrix")
    def get_risk_matrix() -> dict[str, Any]:
        records = []
        for loc in risk.town_names():
            for scen in risk.SCENARIO_ORDER:
                index = risk.compute_index(loc, scen)
                records.append(
                    {
                        "location": loc,
                        "scenario": scen,
                        "risk_index": index["index"],
                        "risk_level": index["class"],
                    }
                )
        return {
            "notice": NOTICE,
            "records": records,
            "placeholder": True,
        }

    # -----------------------------------------------------------------
    # /api/spatial-eval
    # -----------------------------------------------------------------
    @app.get("/api/spatial-eval")
    def get_spatial_eval() -> dict[str, Any]:
        raw = data_layer.load_eastern_data()
        eval_results = model_layer.evaluate_spatial_generalization(raw)
        return {
            "notice": NOTICE,
            **eval_results,
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # /api/metrics
    # -----------------------------------------------------------------
    @app.get("/api/flood-story")
    def get_flood_story() -> dict[str, Any]:
        """Real Jan-Feb 2024 Batticaloa rainfall/river data with Bi-LSTM forecasts."""
        story = research_results.flood_story()
        if story is None:
            raise HTTPException(status_code=503, detail="Run scripts/train_temporal_lstm.py first.")
        return story

    @app.get("/api/research-summary")
    def get_research_summary() -> dict[str, Any]:
        """Headline severity, hybrid and forecast results from the experiment outputs."""
        summary = research_results.research_summary()
        if summary is None:
            raise HTTPException(status_code=503, detail="Run the training scripts first.")
        return summary

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        metrics = model_layer.load_metrics()
        severity = model_layer.severity_model_note()
        return {
            "notice": NOTICE,
            "metrics": {
                key: metrics[key]
                for key in (
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "csi",
                    "auc",
                    "kappa",
                    "confusion_matrix",
                    "training_rows",
                    "test_rows",
                )
                if key in metrics
            },
            "per_class": metrics.get("per_class"),
            "hyperparameters": metrics.get("hyperparameters"),
            "reference": metrics.get("reference"),
            "within_tolerance_of_reference": metrics.get(
                "within_tolerance_of_reference"
            ),
            "recall_warning": metrics.get("recall_warning"),
            "kurugama_2024": metrics.get("kurugama_2024"),
            "class_balance": data_layer.target_summary(),
            "severity": severity,
            "severity_counts": data_layer.severity_summary(),
            "confusion_matrix_labels": ["No Flood", "Flood"],
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # /api/feature-importance
    # -----------------------------------------------------------------
    @app.get("/api/feature-importance")
    def get_feature_importance() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            **model_layer.feature_importance(),
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # /api/district-summary
    # -----------------------------------------------------------------
    @app.get("/api/district-summary")
    def get_district_summary() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            "districts": data_layer.district_summary(),
            "note": (
                "Real statistics computed from eastern_sl_flood_data.csv "
                "(all rows synthetic)."
            ),
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # /api/shelters
    # -----------------------------------------------------------------
    @app.get("/api/shelters")
    def get_shelters(
        location: str | None = Query(None, description="town to measure from"),
    ) -> dict[str, Any]:
        cfg = risk.load_config()
        if location is None:
            location = "Batticaloa Town"
        if location not in cfg["towns"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown location {location!r}. "
                    f"Valid options: {', '.join(risk.town_names())}"
                ),
            )
        town_cfg = cfg["towns"][location]
        payload = shelter_layer.shelters_with_distance(
            location, float(town_cfg["latitude"]), float(town_cfg["longitude"])
        )
        payload["notice"] = NOTICE
        payload["district_summary"] = shelter_layer.district_evac_averages()
        return payload

    # -----------------------------------------------------------------
    # /api/presets - three REAL rows from the CSV, for the /predict form
    # -----------------------------------------------------------------
    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            "presets": data_layer.preset_examples(),
            "source": "eastern_sl_flood_data.csv / eastern_sl_severity_data.csv",
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # /api/methodology - everything the methodology page renders
    # -----------------------------------------------------------------
    @app.get("/api/methodology")
    def get_methodology() -> dict[str, Any]:
        metrics = model_layer.load_metrics()
        images = sorted(
            str(path.name)
            for path in data_layer.PROJECT_ROOT.glob("step*.png")
        )
        return {
            "notice": NOTICE,
            "metrics": metrics,
            "feature_importance": model_layer.feature_importance(),
            "severity": model_layer.severity_model_note(),
            "class_balance": data_layer.target_summary(),
            "severity_counts": data_layer.severity_summary(),
            "result_images": images,
            "pipeline": [
                {"step": 1, "name": "Inspect dataset", "script": "step1_inspect_dataset.py",
                 "status": "done"},
                {"step": 2, "name": "Filter Eastern Province rows", "script": "step2_filter_eastern_sl.py",
                 "status": "done"},
                {"step": 3, "name": "Validate Eastern data", "script": "step3_validate_eastern_sl.py",
                 "status": "done"},
                {"step": 4, "name": "Binary flood classification (LightGBM)",
                 "script": "step4_binary_classification_eastern.py", "status": "done"},
                {"step": 5, "name": "Create severity target", "script": "step5_create_severity_target.py",
                 "status": "done"},
                {"step": 6, "name": "Severity classification", "script": "step6_severity_classification.py",
                 "status": "done"},
                {"step": 7, "name": "Spatial severity models: LR, RF, LightGBM, XGBoost, ANN 13-64-32-16-3",
                 "script": "scripts/train_spatial_severity.py", "status": "done",
                 "note": "Three classes, 5-fold CV grid search, district and pre-2025/2025 hold-outs, SHAP and PDP. Synthetic labels."},
                {"step": 8, "name": "LSTM / Bi-LSTM rainfall and discharge forecasts (1-3 days)",
                 "script": "scripts/train_temporal_lstm.py", "status": "done",
                 "note": "Real CHIRPS daily rainfall and GloFAS modelled discharge; temporal and leave-one-town-out hold-outs."},
                {"step": 9, "name": "Hybrid stacking meta-model + SHAP", "script": "scripts/train_hybrid_fusion.py",
                 "status": "done",
                 "note": "Logistic Regression meta-model over spatial scores and Bi-LSTM forecasts. Synthetic labels."},
                {"step": 10, "name": "Dashboards", "script": "app.py (Streamlit) + backend/ + frontend/",
                 "status": "done",
                 "note": "Streamlit is the proposal dashboard; this React site is an extra scenario demo."},
            ],
            "limitations": [
                "All 3,022 Eastern rows (and all 25,000 rows) are synthetic - is_synthetic is True for every row.",
                "Severity has no Medium rows: Low 2,745 and High 277 only, so the model can only output Low or High.",
                f"Recall is {metrics['recall']:.2f} on the held-out test set - many actual floods are missed.",
                "The flood dataset has no real event dates, so the temporal LSTM/Bi-LSTM models use real CHIRPS daily rainfall and modelled GloFAS discharge instead.",
                "No live feeds, sensors or official warning channels are connected.",
                "Not an early-warning tool and not for real emergency decisions.",
                "Slope and TRI are absent from the dataset, so two factors Kurugama et al. (2024) used cannot be compared.",
            ],
            "planned_work": [
                "Obtain a verified flood-event inventory (Disaster Management Centre) to validate on real floods",
                "Obtain Irrigation Department gauge water levels to replace modelled GloFAS discharge",
                "Select a river basin and add DEM-derived slope, TRI, TWI and STI",
            ],
            "references": [
                {
                    "citation": "Kurugama et al. (2024). A comparative spatial analysis of flood susceptibility using machine learning and statistical models.",
                    "note": "Different region and task. Reports F1 0.907, AUC 0.970, Kappa 0.813. Datasets differ; no claim is made that our model performs better.",
                    "our_values": {"f1": 0.529, "auc": 0.944, "kappa": 0.493},
                    "their_values": {"f1": 0.907, "auc": 0.970, "kappa": 0.813},
                },
                {
                    "citation": "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP).",
                    "note": "Method used in step9_shap_eastern_sl.py.",
                },
                {
                    "citation": "Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree.",
                    "note": "The classifier used in steps 4 and 6.",
                },
            ],
            "kurugama_neutral_note": metrics.get("kurugama_2024", {}).get("note"),
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # Result PNGs for the methodology page. Whitelisted by filename so
    # CSVs, source code and the model artefact are NEVER served.
    # -----------------------------------------------------------------
    @app.get("/static/{image_name}")
    def result_image(image_name: str):
        if not image_name.endswith(".png") or "/" in image_name or "\\" in image_name:
            raise HTTPException(status_code=404, detail="Not a result image")
        path = data_layer.PROJECT_ROOT / image_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(str(path), media_type="image/png")

    # -----------------------------------------------------------------
    # Static frontend (production build) with an SPA fallback so that
    # /predict and /methodology deep links work. Unknown paths that are
    # not API routes return index.html; the React router then shows its
    # own "Page not found".
    # -----------------------------------------------------------------
    dist_dir = data_layer.PROJECT_ROOT / "frontend" / "dist"
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str):
            # Never shadow the API.
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Unknown API route")
            # Serve real files shipped in dist (e.g. flood.jpg from public/)
            # before falling back to the SPA shell, so root-level assets load.
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                try:
                    candidate.relative_to(dist_dir.resolve())
                except ValueError:
                    raise HTTPException(status_code=404, detail="Not found")
                if candidate.is_file():
                    return FileResponse(str(candidate))
            index_file = dist_dir / "index.html"
            if not index_file.exists():  # pragma: no cover
                raise HTTPException(status_code=404, detail="frontend/dist not built")
            # no-cache: browsers must re-check the page shell so a new build
            # (with new hashed asset names) shows up without a hard refresh.
            return FileResponse(str(index_file), media_type="text/html", headers={"Cache-Control": "no-cache"})

    # -----------------------------------------------------------------
    # Error handling: never leak a stack trace to the browser.
    # -----------------------------------------------------------------
    @app.exception_handler(Exception)
    def _unhandled(request, exc):  # pragma: no cover - safety net
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "hint": "Check the FastAPI console for the traceback.",
            },
        )

    return app


app = create_app()


def main() -> None:  # pragma: no cover - manual entry point
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    main()
