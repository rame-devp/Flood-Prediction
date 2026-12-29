"""FloodGuard FastAPI application.

Endpoints
---------
GET  /api/config                 - towns, notice text, metadata
GET  /api/village-forecast       - AI flood forecast per village, today + 3 days (updates itself)
GET  /api/live                   - rain falling now (satellites), the latest alerts, time of the newest forecast
GET  /api/village-factors/{id}   - the land factors the AI reads for one village
GET  /api/current-conditions/{t} - Open-Meteo rainfall + GloFAS discharge (context only)
GET  /api/chirps-forecast/{t}    - archived CHIRPS rainfall-only forecast and diagnostics
GET  /api/places                 - every GN division in the real dataset (for search)
GET  /api/places/{gn_id}         - one GN division: observed floods, model prediction, real factors
GET  /api/hazard-map             - GN divisions (GeoJSON) with observed and predicted flooding
GET  /api/metrics                - real-data severity models: test metrics, spatial hold-outs
GET  /api/feature-importance     - SHAP importance of the real factors
GET  /api/district-summary       - real per-district flood statistics
GET  /api/flood-story            - real Jan 2024 rainfall/discharge with Bi-LSTM forecasts
GET  /api/research-summary       - headline model results
GET  /api/methodology            - metrics, data sources, pipeline, limits, references

Starting the server also starts the live system (backend/forecast.py): it watches the rain, runs
scripts/live_forecast.py at once, every 3 hours and more often in rain, and sends the alerts.

Honesty rules enforced here:
  * every response carries the "not an official warning" notice
  * only real observations, model estimates and forecasts are served, never sample values
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import alerts, forecast, weather
from core import data as data_layer
from core import chirps_forecast
from core import real_data
from core import research_results

NOTICE = (
    "Live AI early warning, built by students. Not an official warning. "
    "In danger, call 117 (Disaster Management Centre)."
)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    forecast.start()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="FloodGuard API",
        description=NOTICE,
        version="0.3.0",
        lifespan=_lifespan,
    )

    # A missing real-data file means the pipeline has not been run: say so, do not 500.
    @app.exception_handler(FileNotFoundError)
    def _missing_data(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # the site runs on this computer only, and has nothing private to read
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -----------------------------------------------------------------
    # /api/config
    # -----------------------------------------------------------------
    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            "brand": "FloodGuard",
            "project_title": (
                "AI-Based Flood Hazard Detection and Severity Classification "
                "in Eastern Sri Lanka: A Hybrid Spatial-Temporal Machine "
                "Learning and Deep Learning Framework"
            ),
            "team": "InnovateNexus",
            "locations": list(data_layer.TOWNS),
            "default_location": "Batticaloa Town",
            "districts": data_layer.EASTERN_DISTRICTS,
            "data_sources": real_data.SOURCE_NOTE,
        }

    # -----------------------------------------------------------------
    # /api/village-forecast
    # -----------------------------------------------------------------
    @app.get("/api/village-forecast")
    def get_village_forecast() -> dict[str, Any]:
        """The newest saved forecast (null until the first one is ready) and how the model did in testing."""
        return {"notice": NOTICE, **forecast.status, "today": date.today().isoformat(),
                "forecast": forecast.latest(), "test": forecast.test_scores()}

    @app.get("/api/live")
    def get_live() -> dict[str, Any]:
        """Asked for every half minute by the open page, so it stays small."""
        made = forecast.latest()
        return {"notice": NOTICE, **forecast.status, "today": date.today().isoformat(), "rain": forecast.rain_now(),
                "forecast_made": made and made["issued_at"], "alerts": alerts.recent()[:12],
                "phones_connected": alerts.phones_connected()}

    @app.get("/api/village-factors/{gn_id}")
    def get_village_factors(gn_id: int) -> dict[str, Any]:
        found = forecast.land_factors(gn_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"The AI makes no forecast for GN division {gn_id}.")
        return found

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
        return {"notice": NOTICE, **metrics_payload()}

    def importance_payload() -> dict[str, Any]:
        return {
            "importance_type": "mean |SHAP| over the three classes",
            "source": "LightGBM trained on the real dataset (scripts/train_real_severity.py)",
            "factors": [{"feature": r["feature"], "importance": r["mean_abs_shap"]}
                        for r in real_data.metrics()["shap_lightgbm"]],
        }

    @app.get("/api/feature-importance")
    def get_feature_importance() -> dict[str, Any]:
        return {"notice": NOTICE, **importance_payload()}

    @app.get("/api/district-summary")
    def get_district_summary() -> dict[str, Any]:
        return {
            "notice": NOTICE,
            "districts": real_data.district_summary(),
            "note": "Real statistics over every 100 m place in each district (data/real/web/gn_profiles.csv).",
        }

    # -----------------------------------------------------------------
    # /api/methodology - everything the methodology page renders
    # -----------------------------------------------------------------
    @app.get("/api/methodology")
    def get_methodology() -> dict[str, Any]:
        summary = real_data.dataset_summary()
        return {
            "notice": NOTICE,
            "early_warning": forecast.test_details(),
            "metrics": metrics_payload(),
            "feature_importance": importance_payload(),
            "dataset": {
                "cells": summary["cells"],
                "gn_divisions": summary["gn_divisions"],
                "training_rows": summary["training_rows"],
                "training_class_counts": summary["training_class_counts"],
                "min_observations": summary["min_observations"],
                "factors": [f for f in summary["factors"] if f != "water_pct"],  # in the table, never given to a model
            },
            "data_sources": [
                {"group": "Flood labels", "source": "Copernicus Global Flood Monitoring (GFM): flood extent from every Sentinel-1 radar pass, 20 m, 2015-2026", "licence": "CC BY 4.0"},
                {"group": "Terrain", "source": "Copernicus DEM GLO-30: elevation, slope, curvature, TRI, TWI, STI, HAND, drainage", "licence": "Copernicus DEM licence"},
                {"group": "Rainfall", "source": "CHIRPS v2.0 monthly and daily rainfall, 2015 onward", "licence": "Public domain"},
                {"group": "Land cover", "source": "ESA WorldCover 10 m, 2021", "licence": "CC BY 4.0"},
                {"group": "Vegetation / water", "source": "Copernicus Sentinel-2 L2A NDVI and NDWI, 2026 dry-season median", "licence": "Copernicus open licence"},
                {"group": "Soil", "source": "SoilGrids 2.0, 250 m", "licence": "CC BY 4.0"},
                {"group": "Population", "source": "WorldPop 2024, 100 m", "licence": "CC BY 4.0"},
                {"group": "Roads, hospitals, rivers", "source": "OpenStreetMap via Overpass API", "licence": "ODbL"},
                {"group": "Boundaries", "source": "Survey Department of Sri Lanka (HDX COD-AB): 3 districts, DS and GN divisions", "licence": "CC BY-IGO"},
                {"group": "Rain falling now", "source": "NOAA Enterprise Rain Rate, joined from weather satellites (Himawari over Sri Lanka): a new picture every 10 minutes, 2 km", "licence": "Open data (NOAA)"},
                {"group": "Rain forecast and river flow", "source": "Open-Meteo weather-model rainfall and GloFAS modelled river discharge, with every new forecast", "licence": "CC BY 4.0"},
            ],
            "result_images": sorted(p.name for p in real_data.RESULTS.glob("*.png")),
            "pipeline": [
                {"step": 0, "name": "Study area, GN divisions and 100 m grid", "script": "scripts/real_data/s00_study_area.py", "status": "done"},
                {"step": 1, "name": "Flood labels from 3,438 Sentinel-1 scenes (Copernicus GFM)", "script": "scripts/real_data/s01_gfm_flood.py", "status": "done"},
                {"step": 2, "name": "Terrain factors (Copernicus DEM)", "script": "scripts/real_data/s02_terrain.py", "status": "done"},
                {"step": 3, "name": "Land cover and population", "script": "scripts/real_data/s03_landcover_population.py", "status": "done"},
                {"step": 4, "name": "Roads, hospitals and rivers (OpenStreetMap)", "script": "scripts/real_data/s04_osm.py", "status": "done"},
                {"step": 5, "name": "Soil and long-term rainfall", "script": "scripts/real_data/s05_soil_rain.py", "status": "done"},
                {"step": 6, "name": "Vegetation and water indices (Sentinel-2)", "script": "scripts/real_data/s06_sentinel2_indices.py", "status": "done"},
                {"step": 7, "name": "Join every layer into the dataset", "script": "scripts/real_data/s07_assemble.py", "status": "done"},
                {"step": 8, "name": "Severity models: LR, RF, LightGBM, XGBoost, ANN with spatial validation and SHAP",
                 "script": "scripts/train_real_severity.py", "status": "done",
                 "note": "Test set = 30% of 10 km blocks never seen in training; 5-fold block cross-validation; leave-one-district-out."},
                {"step": 9, "name": "Website files: GN profiles and map", "script": "scripts/real_data/s08_web_export.py", "status": "done"},
                {"step": 10, "name": "LSTM / Bi-LSTM rainfall and discharge forecasts (1-3 days)",
                 "script": "scripts/train_temporal_lstm.py", "status": "done",
                 "note": "Real CHIRPS daily rainfall and GloFAS modelled discharge; temporal and leave-one-town-out hold-outs."},
                {"step": 11, "name": "Early-warning hybrid: LightGBM (machine learning) averaged with a two-branch network (Bi-LSTM for weather + dense layers for land)",
                 "script": "scripts/train_real_hybrid.py", "status": "done",
                 "note": "Each year was predicted by models that knew only earlier years: chosen on 2019-2023, tested on 2024 onward with the rain forecasts that were really available 1-3 days ahead. The live models then learned from every picture."},
                {"step": 12, "name": "New satellite pictures, added by themselves", "script": "scripts/satellite_update.py", "status": "live"},
                {"step": 13, "name": "Rain measured by weather satellites, read every 10 minutes", "script": "core/rain.py", "status": "live"},
                {"step": 14, "name": "Village flood forecast for today and the next 3 days", "script": "scripts/live_forecast.py", "status": "live",
                 "note": "Runs when the site starts, every 3 hours, every 30 minutes while it rains, and at once when rain starts. Earlier forecasts are checked against each new satellite picture."},
                {"step": 15, "name": "Alerts when rain starts and when flooding is expected in more villages", "script": "backend/alerts.py", "status": "live"},
            ],
            "limitations": real_data.LIMITATIONS,
            "planned_work": [
                "Obtain Disaster Management Centre damage records to add depth/impact to the frequency-based severity",
                "Obtain Irrigation Department gauge water levels to replace the modelled GloFAS river discharge",
                "Add the official evacuation-centre list once the Disaster Management Centre provides it",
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
