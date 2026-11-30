"""
risk_service.py
---------------
API logic with NO FastAPI imports, so it can be tested on its own.
It reuses the existing project module (scenario_risk_index.py) for the
formula, scenarios, locations and classification.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Make the existing project module importable from the backend folder
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scenario_risk_index as srx  # noqa: E402  (existing project file)

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
FEATURES = [
    "elevation_m",
    "distance_to_river_m",
    "rainfall_mm",
    "ndvi",
]

SEVERITY_LABELS = {0: "Low", 1: "Medium", 2: "High"}
MODEL_FEATURE_ALIASES = {"rainfall_7d_mm": "rainfall_mm"}

# Risk class -> alert colour (same classes as scenario_risk_index.classify_risk)
ALERT_COLORS = {"Low": "green", "Medium": "yellow", "High": "orange", "Critical": "red"}

MODEL_CANDIDATES = [
    BACKEND_DIR / "lgbm_model.pkl",
    PROJECT_ROOT / "lgbm_model.pkl",
    PROJECT_ROOT / "models" / "lgbm_model.pkl",
    PROJECT_ROOT / "data" / "lgbm_model.pkl",
]


# ---------------------------------------------------------------
# Model helpers (LightGBM severity: 0=Low, 1=Medium, 2=High)
# ---------------------------------------------------------------
def find_model_path():
    """Return the first existing model path, or None."""
    for path in MODEL_CANDIDATES:
        if path.exists():
            return path
    return None


def run_model(model, values):
    """Return a severity label and probabilities ordered as classes 0, 1, 2."""
    model_features = list(getattr(model, "feature_names_in_", FEATURES))
    input_features = [MODEL_FEATURE_ALIASES.get(name, name) for name in model_features]
    missing_features = [name for name in input_features if name not in values]
    if missing_features:
        raise ValueError(
            "Missing prediction features: " + ", ".join(missing_features)
        )

    row = pd.DataFrame(
        [[values[name] for name in input_features]],
        columns=model_features,
    )
    class_probabilities = model.predict_proba(row)[0]
    classes = list(getattr(model, "classes_", [0, 1, 2]))
    probabilities = [0.0, 0.0, 0.0]
    for class_id, probability in zip(classes, class_probabilities):
        class_id = int(class_id)
        if class_id not in SEVERITY_LABELS:
            raise ValueError(f"Unexpected severity class from model: {class_id}")
        probabilities[class_id] = float(probability)

    best = int(np.argmax(probabilities))
    return SEVERITY_LABELS[best], probabilities


# ---------------------------------------------------------------
# Scenario risk index helpers (uses the project formula)
# ---------------------------------------------------------------
def resolve_risk_inputs(req):
    """Turn a request dict into the 5 numbers the formula needs.

    Location: use `location` (one of the 6 project locations) OR give
              elevation_m + distance_to_river_m + historical_floods.
    Scenario: use `scenario` (one of the 5 project scenarios) OR give
              scenario_rainfall + water_level.
    """
    # ----- location -----
    location_name = req.get("location")
    if location_name:
        if location_name not in srx.LOCATIONS:
            raise ValueError(
                f"Unknown location '{location_name}'. "
                f"Choose from: {', '.join(srx.LOCATIONS)}"
            )
        loc = srx.LOCATIONS[location_name]
        elevation = loc["elevation"]
        distance = loc["distance_to_river"]
        history = loc["historical_floods"]
    else:
        elevation = req.get("elevation_m")
        distance = req.get("distance_to_river_m")
        history = req.get("historical_floods")
        missing = [name for name, value in (
            ("elevation_m", elevation),
            ("distance_to_river_m", distance),
            ("historical_floods", history),
        ) if value is None]
        if missing:
            raise ValueError("Give a location, or provide: " + ", ".join(missing))

    # ----- scenario -----
    scenario_name = req.get("scenario")
    if scenario_name:
        if scenario_name not in srx.SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario_name}'. "
                f"Choose from: {', '.join(srx.SCENARIOS)}"
            )
        scen = srx.SCENARIOS[scenario_name]
        rainfall = scen["rainfall"]
        water_level = scen["water_level"]
    else:
        rainfall = req.get("scenario_rainfall")
        water_level = req.get("water_level")
        missing = [name for name, value in (
            ("scenario_rainfall", rainfall),
            ("water_level", water_level),
        ) if value is None]
        if missing:
            raise ValueError("Give a scenario, or provide: " + ", ".join(missing))

    return {
        "location": location_name or "Custom location",
        "scenario": scenario_name or "Custom scenario",
        "rainfall_mm": rainfall,
        "water_level_m": water_level,
        "elevation_m": elevation,
        "distance_to_river_m": distance,
        "historical_floods": history,
    }


def contribution_breakdown(inputs):
    """How many points each factor adds to the Risk Index."""
    w = srx.WEIGHTS
    n = srx._normalize
    parts = [
        ("Rainfall", w["rainfall"] * n(inputs["rainfall_mm"], srx.MAX_RAINFALL), w["rainfall"]),
        ("Water level", w["water_level"] * n(inputs["water_level_m"], srx.MAX_WATER_LEVEL), w["water_level"]),
        ("Low elevation", w["elevation"] * (1 - n(inputs["elevation_m"], srx.MAX_ELEVATION)), w["elevation"]),
        ("Near river", w["river_distance"] * (1 - n(inputs["distance_to_river_m"], srx.MAX_RIVER_DIST)), w["river_distance"]),
        ("Past floods", w["history"] * n(inputs["historical_floods"], srx.MAX_HISTORY), w["history"]),
    ]
    return [
        {"factor": name, "contribution": round(float(value), 4), "max": maximum}
        for name, value, maximum in parts
    ]


def compute_risk_response(req):
    """Full response for POST /risk-index."""
    inputs = resolve_risk_inputs(req)
    risk = srx.calculate_risk_index(
        rainfall=inputs["rainfall_mm"],
        water_level=inputs["water_level_m"],
        elevation=inputs["elevation_m"],
        distance_to_river=inputs["distance_to_river_m"],
        historical_floods=inputs["historical_floods"],
    )
    label, _emoji = srx.classify_risk(risk)
    return {
        "risk_index": risk,
        "severity": label,
        "alert_level": f"{label} Alert",
        "alert_color": ALERT_COLORS[label],
        "location": inputs["location"],
        "scenario": inputs["scenario"],
        "inputs": inputs,
        "breakdown": contribution_breakdown(inputs),
    }


def risk_matrix_records():
    """All 6 locations x 5 scenarios as a list of plain dicts."""
    df = srx.run_pipeline().drop(columns="Symbol")
    return json.loads(df.to_json(orient="records"))


def ensure_outputs():
    """Create the CSV files and charts if they do not exist yet."""
    heatmap = srx.FIG_DIR / "risk_index_heatmap.png"
    bar_chart = srx.FIG_DIR / "risk_index_bar_chart.png"
    if heatmap.exists() and bar_chart.exists():
        return
    results = srx.run_pipeline()
    matrix = srx.save_results(results)
    srx.plot_bar_chart(results)
    srx.plot_heatmap(matrix)
