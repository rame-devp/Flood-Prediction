"""Project paths and the real CHIRPS rainfall used for the dashboard scenarios.

The real flood data lives in core/real_data.py.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RISK_CONFIG_YAML = PROJECT_ROOT / "risk_config.yaml"
SHELTERS_JSON = PROJECT_ROOT / "shelters.json"
DAILY_RAINFALL_CSV = PROJECT_ROOT / "data" / "daily" / "chirps_daily_rainfall.csv"
EASTERN_DISTRICTS = ["Ampara", "Batticaloa", "Trincomalee"]


def real_7day_rainfall() -> pd.Series:
    """Every complete 7-day CHIRPS rainfall total at the six towns, 2015 onward."""
    data = pd.read_csv(DAILY_RAINFALL_CSV, parse_dates=["date"]).sort_values(["site", "date"])
    totals = data.groupby("site").rolling("7D", on="date", min_periods=7)["rainfall_mm"].sum()
    return totals.dropna()


@lru_cache(maxsize=1)
def scenario_rainfall_percentiles() -> dict[str, float]:
    """Percentiles of real 7-day rainfall used by the scenarios.

    Normal = p50, Moderate = p75, Heavy = p90, Extreme = p99, plus the
    observed maximum used to normalise the risk index.
    """
    totals = real_7day_rainfall()
    quantiles = totals.quantile([0.50, 0.75, 0.90, 0.99])
    return {
        "p50": float(quantiles.loc[0.50]),
        "p75": float(quantiles.loc[0.75]),
        "p90": float(quantiles.loc[0.90]),
        "p99": float(quantiles.loc[0.99]),
        "max": float(totals.max()),
    }
