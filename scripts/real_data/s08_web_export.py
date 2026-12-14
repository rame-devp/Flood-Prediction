"""Step 8: the small files the website reads (data/real/web/).

Run after s07_assemble.py and scripts/train_real_severity.py.

  gn_profiles.csv   one row per GN division: observed flooding (GFM 2015-2026), the map model's
                    predicted class shares, and the median of each real factor over the division
  gn_map.geojson    GN division outlines in WGS 84 (simplified to ~20 m) with the map values
  towns.json        real baselines for the six dashboard towns (cells within 2 km of the town),
                    used by the dashboard risk index instead of the old synthetic district means
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

from common import CRS, REAL, ROOT, load_grid

WEB = REAL / "web"
PREDICTIONS = ROOT / "experiments" / "real_severity" / "cell_predictions.parquet"
TOWN_RADIUS_M = 2000
FACTORS = [
    "elevation_m", "slope_deg", "hand_m", "twi", "distance_to_drainage_m", "distance_to_river_m",
    "rain_mean_annual_mm", "rain_nem_mean_mm", "rain_p95_month_mm",
    "built_up_pct", "cropland_pct", "tree_pct", "wetland_pct", "ndvi", "ndwi",
    "clay_pct", "sand_pct", "population_density_per_km2", "distance_to_road_m", "distance_to_hospital_m",
]


def load_cells() -> pd.DataFrame:
    cells = pd.read_parquet(REAL / "eastern_sl_real_cells.parquet")
    missing = [f for f in FACTORS if f not in cells.columns]
    assert not missing, f"factors missing from the dataset: {missing}"
    pred = pd.read_parquet(PREDICTIONS)[["cell_row", "cell_col", "p_low", "p_medium", "p_high", "predicted"]]
    cells = cells.merge(pred, on=["cell_row", "cell_col"], how="left", validate="one_to_one")
    assert cells["p_low"].notna().all(), "some cells have no model prediction"
    return cells


def gn_profiles(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells[cells["gn_id"] > 0]
    share = lambda col, value: (col, lambda s: float((s == value).mean()))
    prof = cells.groupby("gn_id").agg(
        name=("adm4_name", "first"), pcode=("adm4_pcode", "first"), ds_division=("adm3_name", "first"), district=("district", "first"),
        cells=("severity", "size"),
        latitude=("latitude", "mean"), longitude=("longitude", "mean"),
        mean_flood_days=("flood_days", "mean"), max_flood_days=("flood_days", "max"),
        flooded_share=("ever_flooded", "mean"),
        observed_low=share("severity", "Low"), observed_medium=share("severity", "Medium"),
        observed_high=share("severity", "High"),
        predicted_low=share("predicted", "Low"), predicted_medium=share("predicted", "Medium"),
        predicted_high=share("predicted", "High"),
        p_flood=("p_low", lambda s: float(1 - s.mean())), p_high=("p_high", "mean"),
        landcover=("landcover_class", lambda s: s.mode().iat[0]),
        **{f: (f, "median") for f in FACTORS},
    ).reset_index()
    # the official boundary data leaves some GN names blank; label them by P-code so the search lists them
    blank = prof["name"].fillna("").astype(str).str.strip() == ""
    prof.loc[blank, "name"] = "Unnamed GN (" + prof.loc[blank, "pcode"].fillna("no code").astype(str) + ")"
    return prof.drop(columns="pcode").round(4)


def read_gn() -> gpd.GeoDataFrame:
    # s00 writes this file in UTM 44N; GeoJSON readers may not keep that CRS, so state it
    return gpd.read_file(REAL / "gn_divisions.geojson").set_crs(CRS, allow_override=True)


def gn_map(prof: pd.DataFrame) -> gpd.GeoDataFrame:
    gn = read_gn()[["gn_id", "geometry"]]
    gn["geometry"] = gn.geometry.simplify(20, preserve_topology=True)
    keep = ["gn_id", "name", "ds_division", "district", "cells", "mean_flood_days", "flooded_share",
            "p_flood", "p_high"]
    # GN divisions with no usable cells (all permanent water / too few radar looks) keep null values
    return gn.merge(prof[keep], on="gn_id", how="left").to_crs(4326)


def towns(cells: pd.DataFrame, gn: gpd.GeoDataFrame) -> dict:
    cfg = yaml.safe_load((ROOT / "risk_config.yaml").read_text(encoding="utf-8"))["towns"]
    grid = load_grid()
    xs, ys = grid["transform"] * (cells["cell_col"].to_numpy() + 0.5, cells["cell_row"].to_numpy() + 0.5)
    pts = gpd.GeoDataFrame({"town": list(cfg)}, geometry=gpd.points_from_xy(
        [c["longitude"] for c in cfg.values()], [c["latitude"] for c in cfg.values()]), crs=4326)
    hits = gpd.sjoin(pts.to_crs(CRS), gn[["gn_id", "adm4_name", "geometry"]], how="inner", predicate="within")
    hits = hits.drop_duplicates("town").set_index("town")
    out = {}
    for town, pt in zip(pts["town"], pts.to_crs(CRS).geometry):
        near = cells[np.hypot(xs - pt.x, ys - pt.y) <= TOWN_RADIUS_M]
        assert len(near) > 0, f"no dataset cells within {TOWN_RADIUS_M} m of {town}"
        out[town] = {
            "gn_id": int(hits.at[town, "gn_id"]) if town in hits.index else None,
            "gn_name": str(hits.at[town, "adm4_name"]) if town in hits.index else None,
            "cells": int(len(near)),
            "elevation_m": round(float(near["elevation_m"].median()), 2),
            "distance_to_river_m": round(float(near["distance_to_river_m"].median()), 1),
            "mean_flood_days": round(float(near["flood_days"].mean()), 3),
            "flooded_share": round(float(near["ever_flooded"].mean()), 4),
        }
    # references put each factor on 0..1: 99th percentile over every cell, so one outlier cannot dominate
    refs = {
        "elevation_ref_m": round(float(cells["elevation_m"].quantile(0.99)), 2),
        "distance_ref_m": round(float(cells["distance_to_river_m"].quantile(0.99)), 1),
        "flood_days_ref": round(float(cells["flood_days"].quantile(0.99)), 3),
    }
    return {"radius_m": TOWN_RADIUS_M, "towns": out, "normalisation": refs,
            "source": "data/real/eastern_sl_real_cells.parquet (Copernicus DEM, OpenStreetMap, Copernicus GFM)"}


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    cells = load_cells()
    prof = gn_profiles(cells)
    prof.to_csv(WEB / "gn_profiles.csv", index=False)
    gmap = gn_map(prof)
    gmap.to_file(WEB / "gn_map.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    t = towns(cells, read_gn())
    (WEB / "towns.json").write_text(json.dumps(t, indent=2))

    # self-checks: every mapped division has a profile, shares add up, ids are unique
    assert prof["gn_id"].is_unique and set(prof["gn_id"]) <= set(gmap["gn_id"])
    assert prof["name"].str.strip().ne("").all(), "a GN division has no name"
    for kind in ("observed", "predicted"):
        total = prof[[f"{kind}_low", f"{kind}_medium", f"{kind}_high"]].sum(axis=1)
        assert np.allclose(total, 1, atol=1e-3), f"{kind} shares do not sum to 1"
    assert len(t["towns"]) == 6
    print(f"gn_profiles: {len(prof)} divisions with data of {len(gmap)} mapped; "
          f"gn_map.geojson {(WEB / 'gn_map.geojson').stat().st_size / 1e6:.1f} MB")
    print(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
