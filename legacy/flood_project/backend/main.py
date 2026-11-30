import math
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import requests  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import risk_service as svc  # noqa: E402

OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY", "")

srx = svc.srx  # the existing project module (scenario_risk_index.py)

state = {"model": None, "model_path": None, "dataset": {"loaded": False}}

# Make sure charts/CSVs exist, then serve the charts at /figures/...
svc.ensure_outputs()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) Model is optional: scenario risk features work even without it
    model_path = svc.find_model_path()
    if model_path is not None:
        state["model"] = joblib.load(model_path)
        state["model_path"] = str(model_path)
        print(f"[OK] Model loaded: {model_path}")
    else:
        print("[WARNING] lgbm_model.pkl not found. /predict will return 503 "
              "until you copy the model to the backend folder and restart.")

    # 2) Dataset is only used for information (/health)
    df = srx.load_dataset()
    if df is not None:
        state["dataset"] = {
            "loaded": True,
            "rows": int(df.shape[0]),
            "columns": [str(c) for c in df.columns],
        }
    yield
    state["model"] = None


app = FastAPI(title="Flood Risk Prediction API - Eastern SL", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/figures", StaticFiles(directory=str(srx.FIG_DIR)), name="figures")


# ---------------------------------------------------------------
# Request models
# ---------------------------------------------------------------
class FloodFeatures(BaseModel):
    elevation_m: float = Field(..., ge=-50, le=3000)
    distance_to_river_m: float = Field(..., ge=0, le=100000)
    rainfall_mm: float = Field(..., ge=0, le=2000)
    ndvi: float = Field(..., ge=-1, le=1)


class RiskRequest(BaseModel):
    # Option A: use project data
    location: Optional[str] = None
    scenario: Optional[str] = None
    # Option B: custom values
    scenario_rainfall: Optional[float] = Field(None, ge=0, le=2000)
    water_level: Optional[float] = Field(None, ge=0, le=50)
    elevation_m: Optional[float] = Field(None, ge=0, le=3000)
    distance_to_river_m: Optional[float] = Field(None, ge=0, le=100000)
    historical_floods: Optional[float] = Field(None, ge=0, le=1000)
    # The other model features may be sent too; the project formula ignores them
    slope_degree: Optional[float] = Field(None, ge=0, le=90)
    rainfall_mm: Optional[float] = Field(None, ge=0, le=2000)
    ndvi: Optional[float] = Field(None, ge=-1, le=1)
    distance_to_road_m: Optional[float] = Field(None, ge=0, le=100000)


# ---------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_path": state["model_path"],
        "dataset": state["dataset"],
    }


@app.get("/locations")
def locations():
    return srx.LOCATIONS


@app.get("/scenarios")
def scenarios():
    return srx.SCENARIOS


@app.get("/risk-matrix")
def risk_matrix():
    return svc.risk_matrix_records()


@app.get("/live-weather/{district}")
def live_weather(district: str):
    if not OPENWEATHERMAP_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="OpenWeatherMap API key is not configured. Set OPENWEATHERMAP_API_KEY and restart the backend.",
        )

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "q": f"{district},LK",
                "appid": OPENWEATHERMAP_API_KEY,
            },
            timeout=10,
        )
        response.raise_for_status()
        weather_data = response.json()
    except requests.Timeout as err:
        raise HTTPException(
            status_code=504, detail="Timed out while contacting OpenWeatherMap."
        ) from err
    except requests.RequestException as err:
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap request failed."
        ) from err
    except ValueError as err:
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap returned invalid JSON."
        ) from err

    if not isinstance(weather_data, dict):
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap returned an invalid response."
        )

    rain = weather_data.get("rain") or {}
    if not isinstance(rain, dict):
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap returned invalid rainfall data."
        )
    rainfall = rain.get("1h", rain.get("3h", 0))
    try:
        rainfall = float(rainfall)
    except (TypeError, ValueError) as err:
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap returned invalid rainfall data."
        ) from err
    if not math.isfinite(rainfall) or rainfall < 0:
        raise HTTPException(
            status_code=502, detail="OpenWeatherMap returned invalid rainfall data."
        )

    return {"district": district, "current_rainfall_mm": rainfall}


@app.post("/predict")
def predict(features: FloodFeatures):
    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model file lgbm_model.pkl not found. Copy it into the backend "
                   "folder and restart the server.",
        )
    try:
        severity, probabilities = svc.run_model(state["model"], features.model_dump())
    except Exception as err:  # wrong feature order/count, version mismatch, etc.
        raise HTTPException(status_code=500, detail=f"Model error: {err}")
    return {"severity": severity, "probabilities": probabilities}


@app.post("/risk-index")
def risk_index(request: RiskRequest):
    try:
        return svc.compute_risk_response(request.model_dump(exclude_none=True))
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
