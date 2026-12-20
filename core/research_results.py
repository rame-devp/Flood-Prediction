"""Read-only access to the proposal-aligned experiment outputs.

Used by the Streamlit dashboard (app.py). Each loader returns ``None`` when a
training script has not been run yet, so the dashboard can say so instead of
crashing (NFR-10).

Experiment folders:
    experiments/temporal_lstm/      scripts/train_temporal_lstm.py
    experiments/chirps_rainfall_forecast/  scripts/train_chirps_rainfall_forecast.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from core.data import PROJECT_ROOT

EXPERIMENTS = PROJECT_ROOT / "experiments"
TEMPORAL_DIR = EXPERIMENTS / "temporal_lstm"
MONTHLY_DIR = EXPERIMENTS / "chirps_rainfall_forecast"
DAILY_DIR = PROJECT_ROOT / "data" / "daily"


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _csv(path: Path, **kwargs) -> pd.DataFrame | None:
    return pd.read_csv(path, **kwargs) if path.is_file() else None


def temporal_metrics() -> dict | None:
    return _json(TEMPORAL_DIR / "metrics.json")


def monthly_metrics() -> dict | None:
    return _json(MONTHLY_DIR / "metrics.json")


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
