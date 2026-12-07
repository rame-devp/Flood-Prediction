"""Step 7: join every real layer into the modelling dataset.

Outputs (data/real/):
  eastern_sl_real_cells.parquet   every 100 m cell in the 3 districts with labels + factors (not in git)
  eastern_sl_real_training.csv    stratified sample used for model training (in git)
  eastern_sl_real_gn.csv          GN-division summary (for the GN-level map)
  DATA_CARD.md                    what every column is, where it came from, licence

Labels (from Copernicus GFM, Sentinel-1, 2015-2026):
  ever_flooded   1 if GFM flagged the cell as flooded on at least one date
  flood_days     number of distinct dates the cell was seen flooded
  severity       Low    = never seen flooded
                 Medium = flooded on 1..k dates
                 High   = flooded on more than k dates, k = median flood_days of flooded cells
Cells with fewer than MIN_OBS satellite observations, or in permanent water, are dropped.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pyproj import Transformer

from common import CRS, LAYERS, REAL, load_grid, read_layer

MIN_OBS = 30
SAMPLE_PER_CLASS = 20_000
SEED = 42
ID_LAYERS = {"district_id", "gn_id"}
LABEL_LAYERS = {"gfm_n_obs", "gfm_n_flood", "gfm_flood_days", "gfm_permanent_water"}
CATEGORICAL = {"landcover_class", "soil_wrb_class"}
WORLDCOVER = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built_up", 60: "bare",
              80: "water", 90: "wetland", 95: "mangrove"}


def main():
    grid = load_grid()
    factor_names = sorted(p.stem for p in LAYERS.glob("*.tif") if p.stem not in ID_LAYERS | LABEL_LAYERS)
    district = np.nan_to_num(read_layer("district_id")).astype("int8")
    gn = np.nan_to_num(read_layer("gn_id")).astype("int32")
    n_obs = np.nan_to_num(read_layer("gfm_n_obs"))
    days = np.nan_to_num(read_layer("gfm_flood_days"))
    permanent = np.nan_to_num(read_layer("gfm_permanent_water")) > 0

    keep = (district > 0) & ~permanent & (n_obs >= MIN_OBS)
    rows, cols = np.nonzero(keep)
    xs, ys = grid["transform"] * (cols + 0.5, rows + 0.5)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(xs, ys)
    codes = {1: "Ampara", 2: "Batticaloa", 3: "Trincomalee"}   # order written by s00
    df = pd.DataFrame({
        "cell_row": rows, "cell_col": cols, "latitude": np.round(lat, 5), "longitude": np.round(lon, 5),
        "district": pd.Series(district[keep]).map(codes).values, "gn_id": gn[keep],
        "gfm_observations": n_obs[keep].astype("int32"), "flood_days": days[keep].astype("int32"),
    })
    for name in factor_names:
        df[name] = read_layer(name)[keep]
    df["ever_flooded"] = (df["flood_days"] > 0).astype("int8")
    k = int(df.loc[df["flood_days"] > 0, "flood_days"].median())
    df["severity"] = np.select([df["flood_days"] == 0, df["flood_days"] <= k], ["Low", "Medium"], "High")
    df["landcover_class"] = df["landcover_class"].map(WORLDCOVER).fillna("other")
    df["soil_wrb_class"] = df["soil_wrb_class"].fillna(-1).astype(int).astype(str)
    # 10 km spatial blocks for spatial cross-validation
    df["block_10km"] = ((xs // 10_000).astype(int) * 1000 + (ys // 10_000).astype(int))

    features = json.loads((REAL / "gn_divisions.geojson").read_text(encoding="utf-8"))["features"]
    props = pd.DataFrame([f["properties"] for f in features])[
        ["gn_id", "adm4_name", "adm4_pcode", "adm3_name", "adm3_pcode"]]
    df = df.merge(props, on="gn_id", how="left")

    df.to_parquet(REAL / "eastern_sl_real_cells.parquet", index=False)

    # pandas 3 groupby.apply drops the grouping column, so sample each class explicitly
    sample = pd.concat([g.sample(min(len(g), SAMPLE_PER_CLASS), random_state=SEED)
                        for _, g in df.groupby("severity")])
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    assert sample["severity"].notna().all() and set(sample["severity"]) == set(df["severity"])
    sample.to_csv(REAL / "eastern_sl_real_training.csv", index=False)

    gn_tab = df.groupby(["gn_id", "adm4_name", "adm4_pcode", "adm3_name", "district"]).agg(
        cells=("severity", "size"),
        ever_flooded_share=("ever_flooded", "mean"),
        mean_flood_days=("flood_days", "mean"),
        high_share=("severity", lambda s: (s == "High").mean()),
        elevation_m=("elevation_m", "mean"), hand_m=("hand_m", "mean"),
        population_density_per_km2=("population_density_per_km2", "mean"),
    ).reset_index()
    gn_tab.to_csv(REAL / "eastern_sl_real_gn.csv", index=False)

    counts = df["severity"].value_counts().to_dict()
    summary = {"cells": len(df), "min_observations": MIN_OBS, "medium_high_cutoff_flood_days": k,
               "class_counts_all_cells": counts, "training_rows": len(sample),
               "training_class_counts": sample["severity"].value_counts().to_dict(),
               "factors": factor_names, "gn_divisions": int(gn_tab.shape[0])}
    (REAL / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
