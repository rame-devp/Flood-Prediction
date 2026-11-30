"""Three-class severity labels and the spatial predictor set (proposal Table 4/5).

Why the thresholds differ from proposal Table 4
-----------------------------------------------
Table 4 proposed Low < 100 sqm, Medium 100-500 sqm, High > 500 sqm "to be
reconciled" once data were assembled. In the Eastern dataset every non-flood
row has 0 sqm and every flood row has at least 648 sqm, so those cut-offs give
0 Medium rows and the "severity" label collapses into flood yes/no.

Reconciled rule (applied here, approved by the team on 2026-11-01):
    Low    = no flood recorded (inundation_area_sqm == 0)
    Medium = flood with area <= median flooded area
    High   = flood with area  > median flooded area

All labels remain SYNTHETIC (is_synthetic == True for every row).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core import data as data_layer

CLASS_NAMES = ["Low", "Medium", "High"]

# 13 predictor variables for the spatial models and the 13-64-32-16-3 ANN.
# Proposal Table 5 names that do not exist in the dataset (slope, aspect,
# curvature, TRI, TWI, STI, distance from road) cannot be used; road_quality
# stands in for road access / exposure.
SPATIAL_NUMERIC = [
    "elevation_m",
    "distance_to_river_m",
    "population_density_per_km2",
    "built_up_percent",
    "rainfall_7d_mm",
    "monthly_rainfall_mm",
    "drainage_index",
    "ndvi",
    "ndwi",
    "historical_flood_count",
]
SPATIAL_CATEGORICAL = ["landcover", "soil_type", "road_quality"]
SPATIAL_FEATURES = SPATIAL_NUMERIC + SPATIAL_CATEGORICAL

PROPOSAL_FEATURES_NOT_IN_DATA = [
    "slope", "aspect", "curvature", "terrain_roughness_index (TRI)",
    "topographic_wetness_index (TWI)", "sediment_transport_index (STI)",
    "distance_from_road",
]

# Never model inputs: they are the target or are computed from it.
LEAKAGE = ["inundation_area_sqm", "flood_risk_score", "flood_occurrence_current_event"]


def medium_high_cutoff(frame: pd.DataFrame) -> float:
    flooded = frame.loc[frame["inundation_area_sqm"] > 0, "inundation_area_sqm"]
    return float(flooded.median())


def label_severity(frame: pd.DataFrame, cutoff: float | None = None) -> pd.Series:
    """Return integer labels 0=Low, 1=Medium, 2=High."""
    if cutoff is None:
        cutoff = medium_high_cutoff(frame)
    area = frame["inundation_area_sqm"].to_numpy()
    labels = np.where(area <= 0, 0, np.where(area <= cutoff, 1, 2))
    return pd.Series(labels, index=frame.index, name="severity_3class")


def load_labelled() -> tuple[pd.DataFrame, pd.Series, float]:
    """Eastern rows, their 3-class labels and the Medium/High cut-off (sqm)."""
    frame = data_layer.load_eastern_data()
    cutoff = medium_high_cutoff(frame)
    return frame, label_severity(frame, cutoff), cutoff


def threshold_description(cutoff: float) -> dict[str, str]:
    return {
        "Low": "no flood recorded (0 sqm)",
        "Medium": f"flooded, area <= {cutoff:,.0f} sqm (median flooded area)",
        "High": f"flooded, area > {cutoff:,.0f} sqm",
    }
