"""Read-only access to the proposal-aligned experiment outputs.

Used by the Streamlit dashboard (app.py). Each loader returns ``None`` when a
training script has not been run yet, so the dashboard can say so instead of
crashing (NFR-10).

Experiment folders:
    experiments/spatial_severity/   scripts/train_spatial_severity.py
    experiments/temporal_lstm/      scripts/train_temporal_lstm.py
    experiments/hybrid_fusion/      scripts/train_hybrid_fusion.py
    experiments/chirps_rainfall_forecast/  scripts/train_chirps_rainfall_forecast.py
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core import risk_index, severity
from core.data import PROJECT_ROOT

EXPERIMENTS = PROJECT_ROOT / "experiments"
SPATIAL_DIR = EXPERIMENTS / "spatial_severity"
TEMPORAL_DIR = EXPERIMENTS / "temporal_lstm"
HYBRID_DIR = EXPERIMENTS / "hybrid_fusion"
MONTHLY_DIR = EXPERIMENTS / "chirps_rainfall_forecast"
DAILY_DIR = PROJECT_ROOT / "data" / "daily"

CLASS_NAMES = severity.CLASS_NAMES


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _csv(path: Path, **kwargs) -> pd.DataFrame | None:
    return pd.read_csv(path, **kwargs) if path.is_file() else None


def spatial_metrics() -> dict | None:
    return _json(SPATIAL_DIR / "metrics.json")


def temporal_metrics() -> dict | None:
    return _json(TEMPORAL_DIR / "metrics.json")


def hybrid_metrics() -> dict | None:
    return _json(HYBRID_DIR / "metrics.json")


def monthly_metrics() -> dict | None:
    return _json(MONTHLY_DIR / "metrics.json")


def spatial_comparison() -> pd.DataFrame | None:
    return _csv(SPATIAL_DIR / "model_comparison.csv")


def hybrid_comparison() -> pd.DataFrame | None:
    return _csv(HYBRID_DIR / "model_comparison.csv")


def lead_time_metrics() -> pd.DataFrame | None:
    return _csv(TEMPORAL_DIR / "lead_time_metrics.csv")


def latest_forecast() -> pd.DataFrame | None:
    return _csv(TEMPORAL_DIR / "latest_forecast.csv")


def monthly_forecast() -> pd.DataFrame | None:
    return _csv(MONTHLY_DIR / "next_month_forecast.csv")


def daily_observations() -> pd.DataFrame | None:
    rain = _csv(DAILY_DIR / "chirps_daily_rainfall.csv", parse_dates=["date"])
    flow = _csv(DAILY_DIR / "glofas_daily_discharge.csv", parse_dates=["date"])
    if rain is None or flow is None:
        return None
    return rain[["site", "date", "rainfall_mm", "source"]].merge(
        flow[["site", "date", "discharge_m3s"]], on=["site", "date"], how="outer"
    ).sort_values(["site", "date"])


def vif_table() -> pd.DataFrame | None:
    return _csv(SPATIAL_DIR / "vif.csv")


@lru_cache(maxsize=1)
def _spatial_bundle() -> dict | None:
    path = SPATIAL_DIR / "models.joblib"
    return joblib.load(path) if path.is_file() else None


@lru_cache(maxsize=1)
def _hybrid_bundle() -> dict | None:
    path = HYBRID_DIR / "hybrid_model.joblib"
    return joblib.load(path) if path.is_file() else None


def spatial_probabilities(inputs: dict[str, Any], model_name: str = "LightGBM") -> np.ndarray:
    """Low/Medium/High probabilities from a spatial model for one location.

    Missing values are allowed; the pipelines impute them (NFR-10).
    """
    bundle = _spatial_bundle()
    if bundle is None:
        raise FileNotFoundError("Run scripts/train_spatial_severity.py first.")
    row = {col: inputs.get(col, np.nan) for col in severity.SPATIAL_FEATURES}
    frame = pd.DataFrame([row])
    for col in severity.SPATIAL_NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return bundle["models"][model_name].predict_proba(frame)[0]


def hybrid_probabilities(spatial_probs: np.ndarray, temporal: dict[str, float]) -> np.ndarray:
    """Final Low/Medium/High probabilities from the stacking meta-model."""
    bundle = _hybrid_bundle()
    if bundle is None:
        raise FileNotFoundError("Run scripts/train_hybrid_fusion.py first.")
    row = {
        "spatial_p_medium": float(spatial_probs[1]),
        "spatial_p_high": float(spatial_probs[2]),
        **{k: float(temporal.get(k, np.nan)) for k in (
            "forecast_rainfall_mm_3d", "forecast_discharge_m3s_3d", "observed_rain_7d_mm",
            "observed_rain_30d_mm", "discharge_m3s")},
    }
    row["spatial_flood_x_forecast_rain"] = (row["spatial_p_medium"] + row["spatial_p_high"]) * row["forecast_rainfall_mm_3d"]
    frame = pd.DataFrame([row])[bundle["features"]]
    if frame.isna().any(axis=None):
        raise ValueError("Temporal inputs are incomplete: " + ", ".join(frame.columns[frame.isna().iloc[0]]))
    return bundle["meta_model"].predict_proba(frame)[0]


def latest_temporal_inputs(site: str) -> dict[str, Any] | None:
    """Most recent real readings and Bi-LSTM forecast for one town."""
    obs = daily_observations()
    forecast = latest_forecast()
    if obs is None or forecast is None:
        return None
    g = obs[obs["site"] == site].dropna(subset=["rainfall_mm"]).sort_values("date")
    if g.empty:
        return None
    f = forecast[forecast["site"] == site]
    rain_f = f[f["target"] == "rainfall_mm"]
    flow_f = f[f["target"] == "discharge_m3s"]
    # Use discharge on the same day the rainfall series ends, so every input
    # matches the date the forecast was issued from.
    flow_obs = obs[(obs["site"] == site) & (obs["date"] <= g["date"].max())].dropna(subset=["discharge_m3s"])
    return {
        "data_through": str(g["date"].max().date()),
        "observed_rain_7d_mm": float(g["rainfall_mm"].tail(7).sum()),
        "observed_rain_30d_mm": float(g["rainfall_mm"].tail(30).sum()),
        "discharge_m3s": float(flow_obs["discharge_m3s"].iloc[-1]) if not flow_obs.empty else float("nan"),
        "forecast_rainfall_mm_3d": float(rain_f["forecast"].sum()) if not rain_f.empty else float("nan"),
        "forecast_discharge_m3s_3d": float(flow_f["forecast"].max()) if not flow_f.empty else float("nan"),
        "forecast_dates": sorted(rain_f["forecast_date"].tolist()),
    }


def district_spatial_profile(district: str) -> np.ndarray | None:
    """Mean LightGBM spatial probabilities over a district's (synthetic) rows."""
    scores = _csv(SPATIAL_DIR / "spatial_scores.csv")
    if scores is None:
        return None
    rows = scores[scores["district"] == district]
    return rows[["spatial_p_low", "spatial_p_medium", "spatial_p_high"]].mean().to_numpy()


def flood_story(site: str = "Batticaloa Town", start: str = "2024-01-01", end: str = "2024-02-29") -> dict | None:
    """Daily observed vs Bi-LSTM forecasts around the January 2024 floods (test period).

    Returns ``None`` when the temporal experiment has not been run.
    """
    frames = {}
    for target in ("rainfall_mm", "discharge_m3s"):
        frame = _csv(TEMPORAL_DIR / f"test_predictions_{target}.csv", parse_dates=["first_target_date"])
        if frame is None:
            return None
        frame = frame[(frame["site"] == site) & frame["first_target_date"].between(start, end)]
        frames[target] = frame.sort_values("first_target_date")
    rain, flow = frames["rainfall_mm"], frames["discharge_m3s"]
    if rain.empty or flow.empty:
        return None
    days = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "rain_mm": round(float(r), 1),
            "rain_forecast_mm": round(float(rf), 1),
        }
        for d, r, rf in zip(rain["first_target_date"], rain["observed_t+1"], rain["bilstm_t+1"])
    ]
    flow_by_date = {
        d.strftime("%Y-%m-%d"): (round(float(o), 1), round(float(f1), 1), round(float(f3), 1))
        for d, o, f1, f3 in zip(flow["first_target_date"], flow["observed_t+1"], flow["bilstm_t+1"], flow["bilstm_t+3"])
    }
    for day in days:
        o, f1, f3 = flow_by_date.get(day["date"], (None, None, None))
        day.update({"flow_m3s": o, "flow_forecast_1d": f1, "flow_forecast_3d": f3})
    wettest = max(days, key=lambda d: d["rain_mm"])
    peak = max((d for d in days if d["flow_m3s"] is not None), key=lambda d: d["flow_m3s"])
    lead = lead_time_metrics()
    nse = {}
    if lead is not None:
        for target in ("rainfall_mm", "discharge_m3s"):
            for model in ("Bi-LSTM", "Persistence baseline", "Climatology baseline"):
                rows = lead[(lead["target"] == target) & (lead["model"] == model)].sort_values("lead_day")
                nse[f"{target}|{model}"] = [round(float(v), 2) for v in rows["nse"]]
    return {
        "site": site,
        "period": {"start": start, "end": end},
        "days": days,
        "wettest_day": wettest,
        "peak_flow_day": peak,
        "three_day_rain_mm": round(sum(d["rain_mm"] for d in days if "2024-01-08" <= d["date"] <= "2024-01-10"), 1),
        "nse_by_lead_day": nse,
        "sources": {
            "rain": "CHIRPS v2.0 daily rainfall (real)",
            "flow": "GloFAS river discharge (modelled from real weather)",
            "forecast": "Bi-LSTM, tested on 2024 onward (not used in training)",
        },
    }


def research_summary() -> dict | None:
    """Headline results for the website (all values read from experiment outputs)."""
    spatial, hybrid, temporal = spatial_metrics(), hybrid_metrics(), temporal_metrics()
    if spatial is None or hybrid is None or temporal is None:
        return None
    models = [{"model": name, "f1_macro": r["f1_macro"], "kappa": r["kappa"]}
              for name, r in spatial["test_results"].items()]
    models.append({"model": "Hybrid meta-model",
                   "f1_macro": hybrid["results"]["Hybrid (stacking LR meta-model)"]["f1_macro"],
                   "kappa": hybrid["results"]["Hybrid (stacking LR meta-model)"]["kappa"]})
    flow_loto = temporal["targets"]["discharge_m3s"]["spatial_holdout_leave_one_town_out_bilstm"]
    day1 = [v[0]["nse"] for v in flow_loto.values()]
    return {
        "severity_classes": spatial["data"]["class_counts"],
        "severity_models": models,
        "best_severity_model": spatial["best_model_by_macro_f1"],
        "unseen_town_flow_nse_day1": {"min": round(min(day1), 2), "max": round(max(day1), 2)},
        "labels_synthetic": True,
        "note": "Severity scores use synthetic labels; forecast scores use real rainfall and modelled river data.",
    }


def town_severity_map() -> pd.DataFrame | None:
    """Model-derived severity for each town: hybrid meta-model on the district
    spatial profile plus the town's latest real rainfall/discharge forecast."""
    config = risk_index.load_config()["towns"]
    rows = []
    for town, info in config.items():
        spatial = district_spatial_profile(info["district"])
        temporal = latest_temporal_inputs(town)
        if spatial is None or temporal is None:
            return None
        try:
            probs = hybrid_probabilities(spatial, temporal)
        except (FileNotFoundError, ValueError):
            return None
        rows.append({
            "town": town, "district": info["district"],
            "latitude": float(info["latitude"]), "longitude": float(info["longitude"]),
            "p_low": probs[0], "p_medium": probs[1], "p_high": probs[2],
            "severity": CLASS_NAMES[int(np.argmax(probs))],
            "forecast_rain_3d_mm": temporal["forecast_rainfall_mm_3d"],
            "observed_rain_7d_mm": temporal["observed_rain_7d_mm"],
            "data_through": temporal["data_through"],
        })
    return pd.DataFrame(rows)
