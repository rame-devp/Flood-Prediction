"""Project paths, the six weather towns and how unusual a week of rain is (real CHIRPS).

The real flood data lives in core/real_data.py.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAILY_RAINFALL_CSV = PROJECT_ROOT / "data" / "daily" / "chirps_daily_rainfall.csv"
EASTERN_DISTRICTS = ["Ampara", "Batticaloa", "Trincomalee"]
# Towns whose weather feeds the models; every village uses the nearest one.
TOWNS = {
    "Batticaloa Town": {"district": "Batticaloa", "latitude": 7.7102, "longitude": 81.6924},
    "Kattankudy": {"district": "Batticaloa", "latitude": 7.6786, "longitude": 81.7306},
    "Ampara Town": {"district": "Ampara", "latitude": 7.2975, "longitude": 81.6820},
    "Kalmunai": {"district": "Ampara", "latitude": 7.4091, "longitude": 81.8167},
    "Trincomalee Town": {"district": "Trincomalee", "latitude": 8.5874, "longitude": 81.2152},
    "Kinniya": {"district": "Trincomalee", "latitude": 8.4967, "longitude": 81.1853},
}


def real_7day_rainfall() -> pd.Series:
    """Every complete 7-day CHIRPS rainfall total at the six towns, 2015 onward."""
    data = pd.read_csv(DAILY_RAINFALL_CSV, parse_dates=["date"]).sort_values(["site", "date"])
    totals = data.groupby("site").rolling("7D", on="date", min_periods=7)["rainfall_mm"].sum()
    return totals.dropna()


@lru_cache(maxsize=1)
def scenario_rainfall_percentiles() -> dict[str, float]:
    """Real 7-day rainfall totals that mark a moderate, heavy and extreme week."""
    totals = real_7day_rainfall()
    quantiles = totals.quantile([0.75, 0.90, 0.99])
    return {
        "p75": float(quantiles.loc[0.75]),
        "p90": float(quantiles.loc[0.90]),
        "p99": float(quantiles.loc[0.99]),
    }
