"""Read-only access to the isolated CHIRPS rainfall forecast experiment."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from core.data import PROJECT_ROOT

FORECAST_DIR = PROJECT_ROOT / "experiments" / "chirps_rainfall_forecast"
FORECAST_PATH = FORECAST_DIR / "next_month_forecast.csv"
METRICS_PATH = FORECAST_DIR / "metrics.json"


def forecast_for_location(location: str) -> dict[str, Any]:
    if not FORECAST_PATH.is_file() or not METRICS_PATH.is_file():
        raise FileNotFoundError(
            "CHIRPS rainfall forecast is not trained. Run "
            ".venv\\Scripts\\python.exe scripts\\train_chirps_rainfall_forecast.py."
        )

    forecasts = pd.read_csv(FORECAST_PATH)
    rows = forecasts[forecasts["site"] == location]
    if rows.empty:
        valid = sorted(str(value) for value in forecasts["site"].unique())
        raise ValueError(
            f"Unknown CHIRPS forecast location {location!r}. Valid: {', '.join(valid)}"
        )
    row = rows.iloc[0]
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    validation = metrics["temporal_holdout"]
    beats_baseline = (
        validation["model_mae_mm"] <= validation["seasonal_naive_lag12_mae_mm"]
        and validation["model_rmse_mm"]
        <= validation["seasonal_naive_lag12_rmse_mm"]
    )
    forecast_month = str(row["forecast_month"])
    current_month = date.today().strftime("%Y-%m")
    return {
        "location": location,
        "forecast_month": forecast_month,
        "last_observed_month": str(row["last_observed_month"]),
        "forecast_rainfall_mm": float(row["forecast_rainfall_mm"]),
        "data_status": (
            "historical forecast; archive is stale"
            if forecast_month < current_month
            else "next-month forecast from latest CHIRPS archive data"
        ),
        "archive_stale": forecast_month < current_month,
        "validation": validation,
        "beats_seasonal_naive_baseline": beats_baseline,
        "validation_note": (
            "The model did not outperform the seasonal-naive lag-12 baseline "
            "on the temporal holdout."
            if not beats_baseline
            else "The model matched or outperformed the seasonal-naive lag-12 baseline."
        ),
        "limitations": metrics["limitations"],
        "active_flood_model_uses_chirps": False,
        "notice": (
            "Rainfall-only research forecast, not a current observation, "
            "flood prediction, or warning."
        ),
    }
