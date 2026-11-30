"""Shelter helper for the FloodGuard research prototype.

HONESTY: the three shipped entries are PLACEHOLDERS. No real shelter
names, addresses or phone numbers are used. Distances shown on the site
are computed here with the haversine formula from the selected town to
the placeholder coordinates - they are never invented, but they do not
point at real evacuation centres.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from core import data as data_layer

SHELTERS_PATH = data_layer.SHELTERS_JSON


def load_shelters() -> dict[str, Any]:
    path = Path(SHELTERS_PATH)
    if not path.exists():
        raise FileNotFoundError(f"shelters.json not found at {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "shelters" not in payload:
        raise ValueError("shelters.json must contain a 'shelters' list")
    return payload


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two coordinates."""
    radius_km = 6371.0088  # mean Earth radius
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    return radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def shelters_with_distance(
    town: str, latitude: float, longitude: float
) -> dict[str, Any]:
    """Every placeholder shelter plus its computed distance from a town.

    Sorted nearest-first. ``distance_is_placeholder`` is True whenever the
    distance is measured to a placeholder coordinate.
    """
    payload = load_shelters()
    entries = []
    for shelter in payload["shelters"]:
        distance = haversine_km(
            latitude, longitude, float(shelter["latitude"]), float(shelter["longitude"])
        )
        note = None
        if distance < 0.05:
            note = (
                "0.0 km: this placeholder coordinate is the town coordinate "
                "itself. Not a real evacuation centre."
            )
        entries.append(
            {
                **shelter,
                "distance_km": round(distance, 1),
                "distance_note": note,
                "distance_from_town": town,
                "distance_is_placeholder": bool(shelter.get("is_placeholder", True)),
            }
        )
    entries.sort(key=lambda item: item["distance_km"])
    return {
        "placeholder": True,
        "status": payload.get("status"),
        "note": payload.get("note"),
        "how_distances_are_computed": payload.get("how_distances_are_computed"),
        "shelters": entries,
        "source": "shelters.json",
    }


def district_evac_averages() -> dict[str, dict]:
    """The one REAL shelter-related data point per district.

    Mean nearest_evac_km computed from eastern_sl_flood_data.csv.
    """
    summary = data_layer.district_summary()
    return {
        district: {
            "nearest_evac_km_mean": values["nearest_evac_km_mean"],
            "rows": values["rows"],
            "source": "eastern_sl_flood_data.csv (synthetic data)",
            "placeholder": False,
        }
        for district, values in summary.items()
    }
