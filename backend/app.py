"""FloodGuard FastAPI application.

Endpoints
---------
GET  /api/config                 - locations, scenarios, notice text, metadata
GET  /api/dashboard              - everything the single-page dashboard shows
GET  /api/current-conditions/{t} - Open-Meteo rainfall + GloFAS discharge (context only)
GET  /api/chirps-forecast/{t}    - archived CHIRPS rainfall-only forecast and diagnostics
GET  /api/places                 - every GN division in the real dataset (for search)
GET  /api/places/{gn_id}         - one GN division: observed floods, model prediction, real factors
GET  /api/hazard-map             - GN divisions (GeoJSON) with observed and predicted flooding
GET  /api/metrics                - real-data severity models: test metrics, spatial hold-outs
GET  /api/feature-importance     - SHAP importance of the real factors
GET  /api/district-summary       - real per-district flood statistics
GET  /api/shelters               - placeholder shelters + computed distances
GET  /api/risk-matrix            - 6 towns x 5 scenarios risk index table
GET  /api/flood-story            - real Jan 2024 rainfall/discharge with Bi-LSTM forecasts
GET  /api/research-summary       - headline model results
GET  /api/methodology            - metrics, data sources, pipeline, limits, references

Honesty rules enforced here:
  * every response carries the research-prototype notice
  * placeholder payloads are flagged with "placeholder": true
  * the flood data is real (Copernicus GFM satellite observations); the
    dashboard risk index stays labelled as a team heuristic
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import weather
from core import data as data_layer
from core import chirps_forecast
from core import real_data
from core import research_results
from core import risk_index as risk
from core import shelters as shelter_layer

NOTICE = (
    "Research prototype built on real satellite flood records (Copernicus GFM, 2015-2026). "
    "Not for real emergency decisions."
)
DASHBOARD_DISCLAIMER = (
    "Scenario-based demo. The risk index is a team heuristic over real rainfall and "
    "terrain data; water level is a scenario placeholder. Not from field sensors or "
    "official bulletins."
)
HERO_EYEBROW = (
    "AI-powered flood hazard insights for Eastern Sri Lanka. A research prototype "
    "built on real satellite flood records."
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="FloodGuard API",
        description=NOTICE,
        version="0.2.0",
    )

    # A missing real-data file means the pipeline has not been run: say so, do not 500.
    @app.exception_handler(FileNotFoundError)
    def _missing_data(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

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
                "There is no measured water-level source "
                "(PLACEHOLDER - team to confirm)."
            ),
            "risk_index_note": risk.HEURISTIC_NOTE,
            "data_sources": real_data.SOURCE_NOTE,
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
                    "Percentiles (p50/p75/p90/p99) of real 7-day CHIRPS "
                    "rainfall at the six towns, 2015 onward; Climate "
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
            "district_summary": shelter_layer.district_hospital_distance(),
            "placeholder": True,
        }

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
    # Real places: GN divisions with observed floods and the model prediction
    # -----------------------------------------------------------------
    @app.get("/api/places")
    def get_places() -> dict[str, Any]:
        return {"notice": NOTICE, "places": real_data.place_list(), "source": real_data.SOURCE_NOTE}

    @app.get("/api/places/{gn_id}")
    def get_place(gn_id: int) -> dict[str, Any]:
        profile = real_data.place(gn_id)
        if profile is None:
            raise HTTPException(status_code=404, detail=f"No GN division with id {gn_id} in the real dataset.")
        return {"notice": NOTICE, **profile}

    @app.get("/api/hazard-map")
    def get_hazard_map():
        return FileResponse(str(real_data.gn_map_path()), media_type="application/geo+json")

    @app.get("/api/flood-story")
    def get_flood_story() -> dict[str, Any]:
        """Real Jan-Feb 2024 Batticaloa rainfall/river data with Bi-LSTM forecasts."""
        story = research_results.flood_story()
        if story is None:
            raise HTTPException(status_code=503, detail="Run scripts/train_temporal_lstm.py first.")
        return story

    @app.get("/api/research-summary")
    def get_research_summary() -> dict[str, Any]:
        """Headline real-data severity and forecast results from the experiment outputs."""
        return real_data.research_summary(research_results.temporal_metrics())

    def metrics_payload() -> dict[str, Any]:
        m = real_data.metrics()
        best = m["best_model_by_macro_f1"]
        return {
            "best_model": best,
            "map_model": m["map_model"],
            "models": real_data.model_comparison(),
            "best_model_results": m["test_results"][best],
            "class_names": real_data.CLASSES,
            "class_counts": real_data.dataset_summary()["class_counts_all_cells"],
            "medium_high_cutoff_flood_days": real_data.dataset_summary()["medium_high_cutoff_flood_days"],
            "validation": m["validation"],
            "cross_validation": m["cross_validation"],
            "leave_one_district_out": m["leave_one_district_out"],
            "labels_synthetic": False,
        }

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        return {"notice": NOTICE, **metrics_payload(), "placeholder": False}

    def importance_payload() -> dict[str, Any]:
        return {
            "importance_type": "mean |SHAP| over the three classes",
            "source": "LightGBM trained on the real dataset (scripts/train_real_severity.py)",
            "factors": [{"feature": r["feature"], "importance": r["mean_abs_shap"]}
                        for r in real_data.metrics()["shap_lightgbm"]],
        }

    @app.get("/api/feature-importance")
    def get_feature_importance() -> dict[str, Any]:
        return {"notice": NOTICE, **importance_payload(), "placeholder": False}

    @app.get("/api/district-summary")
    def get_district_summary() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            "districts": real_data.district_summary(),
            "note": "Real statistics over every 100 m place in each district (data/real/web/gn_profiles.csv).",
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
        payload["district_summary"] = shelter_layer.district_hospital_distance()
        return payload

    # -----------------------------------------------------------------
    # /api/methodology - everything the methodology page renders
    # -----------------------------------------------------------------
    @app.get("/api/methodology")
    def get_methodology() -> dict[str, Any]:
        summary = real_data.dataset_summary()
        return {
            "notice": NOTICE,
            "metrics": metrics_payload(),
            "feature_importance": importance_payload(),
            "dataset": {
                "cells": summary["cells"],
                "gn_divisions": summary["gn_divisions"],
                "training_rows": summary["training_rows"],
                "training_class_counts": summary["training_class_counts"],
                "min_observations": summary["min_observations"],
                "factors": summary["factors"],
            },
            "data_sources": [
                {"group": "Flood labels", "source": "Copernicus Global Flood Monitoring (GFM): flood extent from every Sentinel-1 radar pass, 20 m, 2015-2026", "licence": "CC BY 4.0"},
                {"group": "Terrain", "source": "Copernicus DEM GLO-30: elevation, slope, curvature, TRI, TWI, STI, HAND, drainage", "licence": "Copernicus DEM licence"},
                {"group": "Rainfall", "source": "CHIRPS v2.0 monthly and daily rainfall, 2015 onward", "licence": "Public domain"},
                {"group": "Land cover", "source": "ESA WorldCover 10 m, 2021", "licence": "CC BY 4.0"},
                {"group": "Vegetation / water", "source": "Copernicus Sentinel-2 L2A NDVI and NDWI, 2023 dry-season median", "licence": "Copernicus open licence"},
                {"group": "Soil", "source": "SoilGrids 2.0, 250 m", "licence": "CC BY 4.0"},
                {"group": "Population", "source": "WorldPop 2024, 100 m", "licence": "CC BY 4.0"},
                {"group": "Roads, hospitals, rivers", "source": "OpenStreetMap via Overpass API", "licence": "ODbL"},
                {"group": "Boundaries", "source": "Survey Department of Sri Lanka (HDX COD-AB): 3 districts, DS and GN divisions", "licence": "CC BY-IGO"},
                {"group": "Current conditions (context only)", "source": "Open-Meteo weather-model rainfall and GloFAS river discharge", "licence": "CC BY 4.0"},
            ],
            "result_images": sorted(p.name for p in real_data.RESULTS.glob("*.png")),
            "pipeline": [
                {"step": 0, "name": "Study area, GN divisions and 100 m grid", "script": "scripts/real_data/s00_study_area.py", "status": "done"},
                {"step": 1, "name": "Flood labels from 3,423 Sentinel-1 scenes (Copernicus GFM)", "script": "scripts/real_data/s01_gfm_flood.py", "status": "done"},
                {"step": 2, "name": "Terrain factors (Copernicus DEM)", "script": "scripts/real_data/s02_terrain.py", "status": "done"},
                {"step": 3, "name": "Land cover and population", "script": "scripts/real_data/s03_landcover_population.py", "status": "done"},
                {"step": 4, "name": "Roads, hospitals and rivers (OpenStreetMap)", "script": "scripts/real_data/s04_osm.py", "status": "done"},
                {"step": 5, "name": "Soil and long-term rainfall", "script": "scripts/real_data/s05_soil_rain.py", "status": "done"},
                {"step": 6, "name": "Vegetation and water indices (Sentinel-2)", "script": "scripts/real_data/s06_sentinel2_indices.py", "status": "done"},
                {"step": 7, "name": "Join every layer into the dataset", "script": "scripts/real_data/s07_assemble.py", "status": "done"},
                {"step": 8, "name": "Severity models: LR, RF, LightGBM, XGBoost, ANN with spatial validation and SHAP",
                 "script": "scripts/train_real_severity.py", "status": "done",
                 "note": "Test set = 30% of 10 km blocks never seen in training; 5-fold block cross-validation; leave-one-district-out."},
                {"step": 9, "name": "Website files: GN profiles, map and town baselines", "script": "scripts/real_data/s08_web_export.py", "status": "done"},
                {"step": 10, "name": "LSTM / Bi-LSTM rainfall and discharge forecasts (1-3 days)",
                 "script": "scripts/train_temporal_lstm.py", "status": "done",
                 "note": "Real CHIRPS daily rainfall and GloFAS modelled discharge; temporal and leave-one-town-out hold-outs."},
            ],
            "limitations": real_data.LIMITATIONS,
            "planned_work": [
                "Obtain Disaster Management Centre damage records to add depth/impact to the frequency-based severity",
                "Obtain Irrigation Department gauge water levels to replace the water-level scenario input and modelled GloFAS discharge",
                "Replace placeholder shelters with the official evacuation-centre list",
            ],
            "references": [
                {
                    "citation": "Kurugama et al. (2024). A comparative spatial analysis of flood susceptibility using machine learning and statistical models.",
                    "note": "Different region and task. Reports F1 0.907, AUC 0.970, Kappa 0.813. Datasets differ; no claim is made that our model performs better.",
                },
                {
                    "citation": "Copernicus Emergency Management Service (2025). Global Flood Monitoring product user manual.",
                    "note": "Source of the flood labels (ensemble of three Sentinel-1 flood-mapping algorithms).",
                },
                {
                    "citation": "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP).",
                    "note": "Used to rank the real factors (scripts/train_real_severity.py).",
                },
                {
                    "citation": "Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree.",
                    "note": "One of the five severity models.",
                },
            ],
            "placeholder": False,
        }

    # -----------------------------------------------------------------
    # Result PNGs for the methodology page, from experiments/real_severity/.
    # Whitelisted by name so CSVs, source code and model files are NEVER served.
    # -----------------------------------------------------------------
    @app.get("/static/{image_name}")
    def result_image(image_name: str):
        if not image_name.endswith(".png") or "/" in image_name or "\\" in image_name:
            raise HTTPException(status_code=404, detail="Not a result image")
        path = real_data.RESULTS / image_name
        if not path.is_file():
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
