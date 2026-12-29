"""Read-only access to the REAL dataset and the models trained on it.

Everything here is produced by scripts/real_data/ (s00-s08) and
scripts/train_real_severity.py. No synthetic rows are used.

  data/real/dataset_summary.json        row/class counts of the real dataset
  data/real/gfm_gn_flood_events.csv     flooded km2 per GN division per satellite date
  data/real/web/gn_profiles.csv         one row per GN division (observed, predicted, factors)
  data/real/web/gn_map.geojson          GN outlines in WGS 84 for the hazard map
  experiments/real_severity/metrics.json, model_comparison.csv, shap_importance.png
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from core.data import PROJECT_ROOT

REAL = PROJECT_ROOT / "data" / "real"
WEB = REAL / "web"
RESULTS = PROJECT_ROOT / "experiments" / "real_severity"
GN_MAP = WEB / "gn_map.geojson"
CLASSES = ["Low", "Medium", "High"]
SOURCE_NOTE = (
    "Flood history: Copernicus Global Flood Monitoring (Sentinel-1 radar), 2015-2026. "
    "Factors: Copernicus DEM, CHIRPS, ESA WorldCover, Sentinel-2, SoilGrids, WorldPop, OpenStreetMap."
)
LIMITATIONS = [
    "Flood labels are satellite-observed flooding: Sentinel-1 passes every 5-12 days, so a flood that drains between passes is missed. Flood days are a lower bound.",
    "Copernicus GFM excludes places where radar cannot reliably see flooding (dense vegetation, urban areas, sand, radar shadow, terrain distortion). That is most of the forested and hilly land, so the dataset covers the lowlands where floods can be observed, and towns may look drier than they are.",
    "Severity means flood frequency (how often a place was seen flooded), not water depth or damage. No open depth or damage records exist for the region.",
    "The Copernicus DEM is a surface model (it includes trees and buildings), which raises heights slightly in forest and towns.",
    "OpenStreetMap may miss rural roads and clinics.",
    "The live forecast says how much of a village's land is likely to be under water, not how deep the water is.",
    "The live forecast leans to caution: more than half of its warnings turn out to be false alarms.",
    "Villages in dense towns or forest get no AI forecast, because the radar cannot see flooding there.",
    "Rain is measured by weather satellites and forecast by weather models, and river flow is modelled. None of them are gauge readings.",
    "This is not an official warning. Before anyone uses it to decide about evacuation, the Disaster Management Centre (117) must check and approve it.",
]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Real-data file not found: {path.relative_to(PROJECT_ROOT)}. "
            "Run the 'Real data pipeline' GitHub Action (scripts/real_data/)."
        )
    return path


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN/inf (e.g. an undefined AUC) become None."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _json(path: Path) -> dict:
    return _clean(json.loads(_require(path).read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def dataset_summary() -> dict:
    return _json(REAL / "dataset_summary.json")


@lru_cache(maxsize=1)
def metrics() -> dict:
    return _json(RESULTS / "metrics.json")


@lru_cache(maxsize=1)
def profiles() -> pd.DataFrame:
    return pd.read_csv(_require(WEB / "gn_profiles.csv"))


def spoken_name(name: str, ds_division: str) -> str:
    """The village as a person would say it: 51 of the 1,027 have only a code in the official boundary data."""
    return f"an unnamed village in {ds_division}" if name.startswith("Unnamed") else name


@lru_cache(maxsize=1)
def flood_events() -> pd.DataFrame:
    return pd.read_csv(_require(REAL / "gfm_gn_flood_events.csv"))


def gn_map_path() -> Path:
    return _require(GN_MAP)


def _row(record: pd.Series) -> dict:
    return _clean({k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()})


def place_list() -> list[dict]:
    """Every GN division with data, for the place search (sorted by name)."""
    cols = ["gn_id", "name", "ds_division", "district"]
    return [_row(r) for _, r in profiles()[cols].sort_values(["name", "ds_division"]).iterrows()]


def place(gn_id: int) -> dict | None:
    """Profile of one GN division plus its largest observed flood dates."""
    rows = profiles()[profiles()["gn_id"] == gn_id]
    if rows.empty:
        return None
    profile = _row(rows.iloc[0])
    events = flood_events()
    events = events[events["gn_id"] == gn_id]
    top = events.sort_values(["flooded_km2", "date"], ascending=[False, False]).head(10)
    profile["flood_dates"] = [
        {"date": str(d), "flooded_km2": round(float(k), 2)} for d, k in zip(top["date"], top["flooded_km2"])
    ]
    profile["flood_dates_total"] = int(len(events))
    profile["source"] = SOURCE_NOTE
    return profile


def model_comparison() -> list[dict]:
    m = metrics()
    return [{"model": name, **{k: r.get(k) for k in (
        "accuracy", "f1_macro", "precision_macro", "recall_macro", "kappa", "auc_ovr_macro",
        "csi_flood", "brier_multiclass", "expected_calibration_error")}}
        for name, r in m["test_results"].items()]


def district_summary() -> dict[str, dict]:
    """Per district: GN divisions, area, share of area ever seen flooded, mean flood days,
    and the area-weighted average of each division's median distance to a hospital."""
    p = profiles()
    out = {}
    for district, g in p.groupby("district"):
        cells = g["cells"]
        out[str(district)] = {
            "gn_divisions": int(len(g)),
            "area_km2": round(float(cells.sum()) / 100, 1),  # 100 m cells
            "flooded_share": round(float((g["flooded_share"] * cells).sum() / cells.sum()), 4),
            "mean_flood_days": round(float((g["mean_flood_days"] * cells).sum() / cells.sum()), 3),
            "mean_distance_to_hospital_km": round(float((g["distance_to_hospital_m"] * cells).sum() / cells.sum()) / 1000, 2),
            "source": "data/real/web/gn_profiles.csv",
        }
    return out


def research_summary(temporal: dict | None) -> dict:
    """Headline numbers for the home page: real severity models + real/modelled forecasts."""
    m = metrics()
    out = {
        "severity_classes": dataset_summary()["class_counts_all_cells"],
        "severity_models": [{"model": r["model"], "f1_macro": r["f1_macro"], "kappa": r["kappa"]}
                            for r in model_comparison()],
        "best_severity_model": m["best_model_by_macro_f1"],
        "labels_synthetic": False,
        "note": "Severity models are trained on real satellite-observed flooding (Copernicus GFM, 2015-2026); "
                "forecast scores use real CHIRPS rainfall and modelled GloFAS river discharge.",
    }
    if temporal is not None:
        loto = temporal["targets"]["discharge_m3s"]["spatial_holdout_leave_one_town_out_bilstm"]
        day1 = [v[0]["nse"] for v in loto.values()]
        out["unseen_town_flow_nse_day1"] = {"min": round(min(day1), 2), "max": round(max(day1), 2)}
    return out
