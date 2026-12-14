"""Data layer for the FloodGuard research prototype.

Read-only helpers around the three synthetic CSVs shipped with this
project (kept for the original experiment and the Streamlit dashboard),
plus the real CHIRPS daily rainfall used for the dashboard scenarios.
The website's real flood data lives in core/real_data.py.
This module NEVER writes to or modifies those CSVs.

Honesty notes enforced here:
  * every row in the data is synthetic (``is_synthetic == True``)
  * ``flood_risk_score`` and ``inundation_area_sqm`` are target-leakage
    columns and are excluded from the model inputs
  * severity is derived from ``inundation_area_sqm`` and, in this data,
    only the Low and High classes exist (no Medium rows)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FULL_DATASET_CSV = PROJECT_ROOT / "sri_lanka_flood_risk_dataset_25000.csv"
EASTERN_FLOOD_CSV = PROJECT_ROOT / "eastern_sl_flood_data.csv"
EASTERN_SEVERITY_CSV = PROJECT_ROOT / "eastern_sl_severity_data.csv"
RISK_CONFIG_YAML = PROJECT_ROOT / "risk_config.yaml"
SHELTERS_JSON = PROJECT_ROOT / "shelters.json"
DAILY_RAINFALL_CSV = PROJECT_ROOT / "data" / "daily" / "chirps_daily_rainfall.csv"

# ---------------------------------------------------------------------
# Model contract (verified against step4_binary_classification_eastern.py)
# ---------------------------------------------------------------------
TARGET_COLUMN = "flood_occurrence_current_event"

FEATURE_COLUMNS = [
    "elevation_m",
    "distance_to_river_m",
    "landcover",
    "soil_type",
    "population_density_per_km2",
    "built_up_percent",
    "rainfall_7d_mm",
    "monthly_rainfall_mm",
    "drainage_index",
    "ndvi",
    "ndwi",
    "historical_flood_count",
]

# Rainfall-only subset used by the rainfall-only model (per project pivot).
# The flood-occurrence and severity labels still come from the (synthetic)
# Eastern dataset; only the *inputs* are rainfall.
RAINFALL_FEATURES = ["rainfall_7d_mm", "monthly_rainfall_mm"]

CATEGORICAL_COLUMNS = ["landcover", "soil_type"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

# These exist in the CSV but must NEVER be model inputs (target leakage).
LEAKAGE_COLUMNS = ["flood_risk_score", "inundation_area_sqm"]

# Columns the data does not contain, though the FCF brief mentions them.
ABSENT_COLUMNS = ["slope", "tri"]

EASTERN_DISTRICTS = ["Ampara", "Batticaloa", "Trincomalee"]

SEVERITY_COLUMN = "severity"
SEVERITY_BINS = "Low < 100 sqm, Medium 100-500 sqm, High > 500 sqm"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return path


def load_full_dataset() -> pd.DataFrame:
    """Load the 25,000-row island-wide synthetic dataset (read-only)."""
    return pd.read_csv(_require(FULL_DATASET_CSV))


def load_eastern_data() -> pd.DataFrame:
    """Load the 3,022 Eastern Province rows used by the model."""
    return pd.read_csv(_require(EASTERN_FLOOD_CSV))


def load_severity_data() -> pd.DataFrame:
    """Load the severity-labelled Eastern rows (adds ``severity``)."""
    return pd.read_csv(_require(EASTERN_SEVERITY_CSV))


def verify_contract(data: pd.DataFrame | None = None) -> dict:
    """Check the facts the website depends on. Raises if any is wrong."""
    if data is None:
        data = load_eastern_data()

    problems: list[str] = []

    missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
    if missing:
        problems.append(f"missing model input columns: {missing}")

    for col in LEAKAGE_COLUMNS:
        if col in FEATURE_COLUMNS:
            problems.append(f"leakage column used as model input: {col}")

    for col in ABSENT_COLUMNS:
        if col in FEATURE_COLUMNS:
            problems.append(f"column stated absent is listed as input: {col}")

    if TARGET_COLUMN not in data.columns:
        problems.append(f"missing target column: {TARGET_COLUMN}")

    if len(data) != 3022:
        problems.append(f"expected 3,022 Eastern rows, found {len(data):,}")

    counts = data["district"].value_counts().to_dict() if "district" in data.columns else {}
    expected = {"Ampara": 994, "Batticaloa": 1028, "Trincomalee": 1000}
    for district, n in expected.items():
        if counts.get(district) != n:
            problems.append(
                f"{district} expected {n} rows, found {counts.get(district)}"
            )

    if "is_synthetic" in data.columns and not bool(data["is_synthetic"].all()):
        problems.append("not every row has is_synthetic == True")

    if problems:
        raise AssertionError("Dataset contract violated: " + "; ".join(problems))

    return {
        "rows": int(len(data)),
        "district_counts": {k: int(v) for k, v in counts.items()},
        "all_synthetic": True,
        "model_inputs": list(FEATURE_COLUMNS),
        "leakage_excluded": list(LEAKAGE_COLUMNS),
        "absent_columns": list(ABSENT_COLUMNS),
    }


def real_7day_rainfall() -> pd.Series:
    """Every complete 7-day CHIRPS rainfall total at the six towns, 2015 onward (real data)."""
    data = pd.read_csv(_require(DAILY_RAINFALL_CSV), parse_dates=["date"]).sort_values(["site", "date"])
    totals = data.groupby("site").rolling("7D", on="date", min_periods=7)["rainfall_mm"].sum()
    return totals.dropna()


@lru_cache(maxsize=1)
def scenario_rainfall_percentiles() -> dict[str, float]:
    """Percentiles of real 7-day CHIRPS rainfall used by the scenarios.

    Normal = p50, Moderate = p75, Heavy = p90, Extreme = p99, plus the
    observed maximum used to normalise the risk index.
    Climate Change = Extreme x a multiplier that lives in risk_config.yaml.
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


def district_summary() -> dict[str, dict]:
    """Per-district real data points: row counts and mean nearest_evac_km."""
    data = load_eastern_data()
    summary: dict[str, dict] = {}
    for district in EASTERN_DISTRICTS:
        rows = data[data["district"] == district]
        summary[district] = {
            "rows": int(len(rows)),
            "nearest_evac_km_mean": round(float(rows["nearest_evac_km"].mean()), 3),
            "flood_yes": int((rows[TARGET_COLUMN] == "Yes").sum()),
            "flood_no": int((rows[TARGET_COLUMN] == "No").sum()),
            "source": "eastern_sl_flood_data.csv",
        }
    return summary


def severity_summary() -> dict[str, int]:
    """Severity class counts. In this data Medium has zero rows."""
    data = load_severity_data()
    counts = data[SEVERITY_COLUMN].value_counts()
    return {
        "Low": int(counts.get("Low", 0)),
        "Medium": int(counts.get("Medium", 0)),
        "High": int(counts.get("High", 0)),
    }


def target_summary() -> dict[str, int]:
    """Flood-occurrence class counts for the imbalance chart."""
    data = load_eastern_data()
    counts = data[TARGET_COLUMN].value_counts()
    return {"No": int(counts.get("No", 0)), "Yes": int(counts.get("Yes", 0))}


def feature_bounds(feature_columns=None) -> dict:
    """Min / max / default for the model's input features, from the CSV.

    Defaults are the column medians for numeric inputs. Used by the /predict
    form so the site never invents a range.
    """
    if feature_columns is None:
        feature_columns = RAINFALL_FEATURES
    data = load_eastern_data()
    bounds: dict = {"numeric": {}, "categorical": {}}

    for col in feature_columns:
        if col in CATEGORICAL_COLUMNS:
            counts = data[col].value_counts(dropna=False)
            options = sorted(str(v) for v in data[col].dropna().unique().tolist())
            bounds["categorical"][col] = {
                "options": options,
                "default": str(counts.index[0]),
                "counts": {str(k): int(v) for k, v in counts.items()},
            }
        else:
            series = data[col]
            bounds["numeric"][col] = {
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
                "mean": round(float(series.mean()), 4),
            }
    return bounds


def preset_examples() -> list[dict]:
    """Three REAL rows from the CSV for the /predict demo presets.

    A flooded row, a non-flooded row, and a severe-flood row
    (High severity, from eastern_sl_severity_data.csv).
    """
    flood = load_eastern_data()
    severity = load_severity_data()

    flood_yes = flood[flood[TARGET_COLUMN] == "Yes"]
    flood_no = flood[flood[TARGET_COLUMN] == "No"]
    high = severity[severity[SEVERITY_COLUMN] == "High"]

    def as_payload(row: pd.Series) -> dict:
        payload = {col: row[col] for col in RAINFALL_FEATURES}
        # JSON-friendly conversion (numpy types -> python)
        return {
            k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
            for k, v in payload.items()
        }

    picks = [
        ("Flooded example (real row)", flood_yes.iloc[0], "Yes", "Low"),
        ("Non-flooded example (real row)", flood_no.iloc[0], "No", "Low"),
        ("High-severity example (real row)", high.iloc[0], "Yes", "High"),
    ]

    examples = []
    for label, row, expected, severity_label in picks:
        payload = as_payload(row)
        examples.append(
            {
                "label": label,
                "record_id": str(row["record_id"]),
                "district": str(row["district"]),
                "inputs": payload,
                "actual_flood_occurrence": expected,
                "actual_severity": severity_label,
            }
        )
    return examples
