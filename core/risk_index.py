"""Risk index for the FloodGuard research prototype.

IMPORTANT: this is a TEAM HEURISTIC, not a trained model and not an
official warning system. It is a weighted sum of five normalised inputs,
scaled to 0-1 and classified Low / Medium / High / Critical.

Everything tunable lives in risk_config.yaml, where every weight,
multiplier, per-town baseline and threshold is marked
"PLACEHOLDER - team to confirm".

Inputs per town and scenario:
  rainfall      - percentiles of real 7-day CHIRPS rainfall at the six towns
                  (Normal=p50, Moderate=p75, Heavy=p90, Extreme=p99;
                  Climate Change = Extreme x a PLACEHOLDER multiplier),
                  normalised by the largest observed 7-day total
  water level   - SCENARIO INPUT from risk_config.yaml. There is no
                  measured water-level source (placeholder only).
  elevation     - real: median Copernicus DEM height within 2 km of the town
  distance      - real: median distance to an OpenStreetMap river within 2 km
  historical    - real: mean days seen flooded by Sentinel-1 (Copernicus GFM)
                  within 2 km, 2015-2026
  (data/real/web/towns.json, written by scripts/real_data/s08_web_export.py)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from core import data as data_layer
from core import real_data

CONFIG_PATH = data_layer.RISK_CONFIG_YAML

SCENARIO_ORDER = ["Normal", "Moderate", "Heavy", "Extreme", "Climate Change"]
CLASS_ORDER = ["Low", "Medium", "High", "Critical"]

PLACEHOLDER_NOTE = "PLACEHOLDER - team to confirm"
HEURISTIC_NOTE = (
    "Team heuristic weighted-sum index, not a trained model and not an "
    "official warning. All weights and thresholds are placeholders."
)


class RiskConfigError(ValueError):
    """Raised when risk_config.yaml is missing, malformed or unsafe."""


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Load and sanity-check risk_config.yaml (cached)."""
    path = Path(CONFIG_PATH)
    if not path.exists():
        raise RiskConfigError(f"risk_config.yaml not found at {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise RiskConfigError("risk_config.yaml did not parse to a mapping")

    required = ["weights", "normalisation", "thresholds", "scenarios", "towns", "alerts"]
    missing = [key for key in required if key not in config]
    if missing:
        raise RiskConfigError(f"risk_config.yaml missing sections: {missing}")

    weight_sum = sum(float(v) for v in config["weights"].values())
    if abs(weight_sum - 1.0) > 1e-6:
        raise RiskConfigError(f"weights must sum to 1.0, got {weight_sum}")

    for name in SCENARIO_ORDER:
        if name not in config["scenarios"]:
            raise RiskConfigError(f"risk_config.yaml missing scenario: {name}")

    return config


def _percentiles(config: dict) -> dict[str, float]:
    """Percentiles recomputed from the CSV (config copy is informational)."""
    measured = data_layer.scenario_rainfall_percentiles()
    reference = config.get("scenario_percentiles_reference", {})
    for key, value in measured.items():
        expected = reference.get(key)
        if expected is not None and abs(float(expected) - value) > 0.01:
            raise RiskConfigError(
                f"risk_config.yaml {key}={expected} no longer matches the CSV "
                f"value {value:.3f}; update the file"
            )
    return measured


def scenario_rainfall(scenario: str) -> float:
    """Scenario rainfall in mm per 7 days (from CSV percentiles)."""
    config = load_config()
    if scenario not in config["scenarios"]:
        raise RiskConfigError(f"Unknown scenario: {scenario!r}")
    spec = config["scenarios"][scenario]
    percentiles = _percentiles(config)
    key = spec["rainfall_percentile_key"]
    if key not in percentiles:
        raise RiskConfigError(f"Unknown rainfall percentile key: {key!r}")
    return round(percentiles[key] * float(spec["rainfall_multiplier"]), 3)


def scenario_water_level(scenario: str) -> float:
    """Scenario water level in metres - PLACEHOLDER, no dataset source."""
    config = load_config()
    if scenario not in config["scenarios"]:
        raise RiskConfigError(f"Unknown scenario: {scenario!r}")
    return float(config["scenarios"][scenario]["water_level_m"])


def scenario_multiplier(scenario: str) -> float:
    config = load_config()
    return float(config["scenarios"][scenario]["rainfall_multiplier"])


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def classify(index: float, config: dict | None = None) -> str:
    """Map a 0-1 index onto Low / Medium / High / Critical."""
    config = config or load_config()
    thresholds = config["thresholds"]
    if index < float(thresholds["low_max"]):
        return "Low"
    if index < float(thresholds["medium_max"]):
        return "Medium"
    if index < float(thresholds["high_max"]):
        return "High"
    return "Critical"


def town_names() -> list[str]:
    return list(load_config()["towns"].keys())


def town_district(town: str) -> str:
    config = load_config()
    if town not in config["towns"]:
        raise RiskConfigError(
            f"Unknown town: {town!r}. Valid options: {town_names()}"
        )
    return str(config["towns"][town]["district"])


def compute_index(town: str, scenario: str) -> dict[str, Any]:
    """Compute the heuristic index for one town under one scenario.

    Returns the index (0-1), the class, and the factor breakdown so the
    UI and the tests can show exactly how the number was formed.
    """
    config = load_config()
    if town not in config["towns"]:
        raise RiskConfigError(f"Unknown town: {town!r}. Valid: {town_names()}")
    if scenario not in config["scenarios"]:
        raise RiskConfigError(
            f"Unknown scenario: {scenario!r}. Valid: {SCENARIO_ORDER}"
        )

    weights = {k: float(v) for k, v in config["weights"].items()}
    norm = config["normalisation"]
    town_cfg = config["towns"][town]
    real = real_data.town_baselines()
    base, refs = real["towns"][town], real["normalisation"]

    rainfall_mm = scenario_rainfall(scenario)
    water_m = scenario_water_level(scenario)

    rainfall_factor = _clamp01(rainfall_mm / _percentiles(config)["max"])
    water_factor = _clamp01(water_m / float(norm["water_level_ref_m"]))

    # Real baselines: medians of the 100 m cells within 2 km of the town (scripts/real_data/s08).
    elevation_m = float(base["elevation_m"])
    distance_m = float(base["distance_to_river_m"])
    historical = float(base["mean_flood_days"])

    # Lower elevation = riskier, shorter distance to river = riskier.
    elevation_factor = _clamp01(1.0 - elevation_m / float(refs["elevation_ref_m"]))
    distance_factor = _clamp01(1.0 - distance_m / float(refs["distance_ref_m"]))
    historical_factor = _clamp01(historical / float(refs["flood_days_ref"]))

    factors = {
        "rainfall": round(rainfall_factor, 4),
        "water_level": round(water_factor, 4),
        "elevation": round(elevation_factor, 4),
        "distance_to_river": round(distance_factor, 4),
        "historical_floods": round(historical_factor, 4),
    }

    index = _clamp01(sum(factors[name] * weights[name] for name in weights))
    risk_class = classify(index, config)

    return {
        "town": town,
        "district": str(town_cfg["district"]),
        "scenario": scenario,
        "index": round(index, 4),
        "class": risk_class,
        "factors": factors,
        "weights": weights,
        "inputs": {
            "rainfall_7d_mm": rainfall_mm,
            "water_level_m": water_m,
            "elevation_m_baseline": elevation_m,
            "distance_to_river_m_baseline": distance_m,
            "historical_flood_days_baseline": historical,
        },
        "disclaimer": HEURISTIC_NOTE,
        "placeholder": True,
    }


def all_towns(scenario: str) -> list[dict[str, Any]]:
    """Index + class for all six towns in one scenario."""
    return [compute_index(town, scenario) for town in town_names()]


def index_series(town: str, field: str) -> list[float]:
    """Series across the five scenarios, for the stat-card sparklines."""
    config = load_config()
    if field == "index":
        return [compute_index(town, s)["index"] for s in SCENARIO_ORDER]
    if field == "water_level":
        return [scenario_water_level(s) for s in SCENARIO_ORDER]
    if field == "rainfall":
        return [scenario_rainfall(s) for s in SCENARIO_ORDER]
    raise RiskConfigError(f"Unknown series field: {field!r}")


def alerts_for_scenario(scenario: str) -> list[dict[str, Any]]:
    """Demo alerts: towns at Medium or above, sorted by index descending.

    Label mapping comes from risk_config.yaml:
        Critical -> Urgent, High -> Advisory, Medium/Low -> Info
    Every card carries the disclaimer "Demo alert - not an official warning".
    """
    config = load_config()
    alert_cfg = config["alerts"]
    label_map = alert_cfg["class_to_label"]
    actions = alert_cfg["actions"]
    disclaimer = str(alert_cfg["disclaimer"])

    min_class = str(alert_cfg["min_class_for_alert"])
    min_rank = CLASS_ORDER.index(min_class)

    towns = sorted(all_towns(scenario), key=lambda t: t["index"], reverse=True)
    alerts = []
    for town in towns:
        if CLASS_ORDER.index(town["class"]) < min_rank:
            continue
        label = label_map.get(town["class"], "Info")
        alerts.append(
            {
                "severity_label": label,
                "risk_class": town["class"],
                "location": town["town"],
                "district": town["district"],
                "index": town["index"],
                "recommended_action": actions.get(label, "Stay informed."),
                "disclaimer": disclaimer,
                "placeholder": True,
            }
        )
    return alerts


def alert_counts(scenario: str) -> dict[str, int]:
    """Total demo alerts and how many sit at the most severe level shown."""
    alerts = alerts_for_scenario(scenario)
    if not alerts:
        return {"total": 0, "most_severe_level": "-", "most_severe_count": 0}

    label_priority = ["Urgent", "Advisory", "Info"]
    present = [a["severity_label"] for a in alerts]
    top = next(label for label in label_priority if label in present)
    return {
        "total": len(alerts),
        "most_severe_level": top,
        "most_severe_count": present.count(top),
    }


def alert_series() -> list[int]:
    """Alert count across the five scenarios (sparkline)."""
    return [alert_counts(s)["total"] for s in SCENARIO_ORDER]


def water_level_marker(scenario: str) -> str:
    """Rising / Steady marker versus the Normal scenario."""
    current = scenario_water_level(scenario)
    normal = scenario_water_level("Normal")
    return "Rising" if current > normal else "Steady"


def highest_three(scenario: str) -> list[dict[str, Any]]:
    """The three highest-index towns for the Smart Alert section."""
    towns = sorted(all_towns(scenario), key=lambda t: t["index"], reverse=True)
    config = load_config()
    label_map = config["alerts"]["class_to_label"]
    actions = config["alerts"]["actions"]
    disclaimer = str(config["alerts"]["disclaimer"])

    result = []
    for town in towns[:3]:
        label = label_map.get(town["class"], "Info")
        result.append(
            {
                **town,
                "severity_label": label,
                "recommended_action": actions.get(label, "Stay informed."),
                "disclaimer": disclaimer,
            }
        )
    return result
