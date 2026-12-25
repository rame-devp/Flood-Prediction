"""Step 1: real flood labels from Copernicus Global Flood Monitoring (GFM).

GFM maps flood water automatically from every Sentinel-1 radar scene since
1 January 2015 (ensemble of three algorithms, 20 m, CC BY 4.0).
https://global-flood.emergency.copernicus.eu/  -  data via https://stac.eodc.eu

For each 100 m cell we count, over 2015-2026:
  n_obs    - scenes where the cell was observed and not in GFM's exclusion mask
  n_flood  - of those, scenes where GFM flagged the cell as flooded (>=50 % of it)
Permanent water (GFM reference water mask) is reported separately so rivers,
lagoons and tanks are not counted as floods.

Usage:  python s01_gfm_flood.py [--workers 8] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from itertools import groupby
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from common import CRS, RAW, REAL, download, load_grid, write_layer

CACHE = RAW / "gfm"
FACTOR = 5  # 20 m -> 100 m


def _window_fraction(path: Path, grid: dict, kind: str):
    """Read the part of a GFM tile that covers our grid; return 100 m fractions + transform."""
    with rasterio.open(path) as src:
        left, bottom, right, top = transform_bounds(CRS, src.crs, *grid["bounds"])
        win = from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        # make the window a multiple of FACTOR
        win = rasterio.windows.Window(win.col_off, win.row_off,
                                      win.width // FACTOR * FACTOR, win.height // FACTOR * FACTOR)
        a = src.read(1, window=win)
        tr = src.window_transform(win)
        crs = src.crs
    h, w = a.shape[0] // FACTOR, a.shape[1] // FACTOR
    blocks = lambda m: m.reshape(h, FACTOR, w, FACTOR).mean(axis=(1, 3)).astype("float32")
    if kind == "flood":     # 0 = no flood, 1 = flood, 255 = no data
        return blocks((a != 255).astype("float32")), blocks((a == 1).astype("float32")), tr * tr.scale(FACTOR), crs
    if kind == "mask":      # exclusion / reference water: 1 = flagged, 255 = no data
        return None, blocks((a == 1).astype("float32")), tr * tr.scale(FACTOR), crs
    raise ValueError(kind)


def _to_grid(arr, src_tr, src_crs, grid) -> np.ndarray:
    dst = np.full((grid["height"], grid["width"]), np.nan, dtype="float32")
    reproject(arr, dst, src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=grid["transform"], dst_crs=CRS, dst_nodata=np.nan,
              resampling=Resampling.bilinear)
    return dst


def process_scene(row: dict, grid: dict):
    fpath = download(row["flood"], CACHE / "flood" / Path(row["flood"]).name)
    valid_f, flood_f, tr, crs = _window_fraction(fpath, grid, "flood")
    valid = _to_grid(valid_f, tr, crs, grid)
    flood = _to_grid(flood_f, tr, crs, grid)
    excl = np.zeros_like(valid)
    if row.get("excl"):
        epath = download(row["excl"], CACHE / "excl" / Path(row["excl"]).name)
        _, ex_f, etr, ecrs = _window_fraction(epath, grid, "mask")
        excl = np.nan_to_num(_to_grid(ex_f, etr, ecrs, grid), nan=0.0)
    observed = (np.nan_to_num(valid) >= 0.5) & (excl < 0.5)
    flooded = observed & (np.nan_to_num(flood) >= 0.5)
    # each scene file is used once; keeping all 3,400+ would fill the CI runner's disk
    fpath.unlink(missing_ok=True)
    if row.get("excl"):
        epath.unlink(missing_ok=True)
    return observed, flooded


def list_scenes(path: Path) -> None:
    """Every GFM scene over the study area, 2015 to today."""
    import geopandas as gpd
    from pystac_client import Client

    bbox = list(gpd.read_file(REAL / "districts.geojson").to_crs(4326).total_bounds)
    items = Client.open("https://stac.eodc.eu/api/v1").search(
        collections=["GFM"], bbox=bbox, datetime=f"2015-01-01/{date.today().isoformat()}", limit=500).items()
    href = lambda i, k: i.assets[k].href if k in i.assets else None
    rows = [{"id": i.id, "dt": i.datetime.isoformat(), "tile": i.properties.get("Equi7Tile"),
             "flood": href(i, "ensemble_flood_extent"), "excl": href(i, "exclusion_mask"),
             "refw": href(i, "reference_water_mask"), "flooded_pixels": i.properties.get("flooded_pixels"),
             "version": i.properties.get("processing:version")} for i in items]
    path.write_text(json.dumps(rows))
    print(f"{len(rows)} GFM scenes listed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    grid = load_grid()
    if not (RAW / "gfm_items.json").exists():
        list_scenes(RAW / "gfm_items.json")
    rows = json.loads((RAW / "gfm_items.json").read_text())
    rows = [r for r in rows if r["flood"]]
    rows.sort(key=lambda r: r["dt"])
    if args.limit:
        rows = rows[: args.limit]

    from common import read_layer
    inside = np.nan_to_num(read_layer("district_id")) > 0
    gn = np.nan_to_num(read_layer("gn_id")).astype("int32")

    n_obs = np.zeros((grid["height"], grid["width"]), dtype="uint16")
    n_flood = np.zeros_like(n_obs)
    scene_log, per_date = [], []
    t0, done = time.time(), 0

    def safe(r):
        try:
            return r, process_scene(r, grid), None
        except Exception as exc:  # keep going; record the failure
            return r, None, str(exc)[:200]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for day, group in groupby(rows, key=lambda r: r["dt"][:10]):
            seen = np.zeros(gn.shape, bool)
            wet = np.zeros(gn.shape, bool)
            for r, result, error in pool.map(safe, list(group)):  # one date at a time keeps memory flat
                done += 1
                if error:
                    scene_log.append({"id": r["id"], "dt": r["dt"], "error": error})
                    continue
                observed, flooded = result
                n_obs += observed.astype("uint16")
                n_flood += flooded.astype("uint16")
                seen |= observed
                wet |= flooded
                scene_log.append({"id": r["id"], "dt": r["dt"], "tile": r["tile"],
                                  "observed_km2": float((observed & inside).sum() / 100),
                                  "flooded_km2": float((flooded & inside).sum() / 100)})
            # keep only the in-district cells of each date, as compact bit arrays
            per_date.append((day, np.packbits(seen[inside]), np.packbits(wet[inside])))
            if len(per_date) % 50 == 0:
                print(f"{done}/{len(rows)} scenes, {len(per_date)} dates, {time.time() - t0:.0f}s", flush=True)

    assert sum("error" in x for x in scene_log) <= 0.01 * len(rows), "more than 1% of scenes failed"

    # Permanent water from the GFM reference water masks (all tiles/versions -> max).
    refw = np.zeros((grid["height"], grid["width"]), dtype="float32")
    for href in sorted({r["refw"] for r in rows if r.get("refw")}):
        p = download(href, CACHE / "refwater" / Path(href).name)
        _, frac, tr, crs = _window_fraction(p, grid, "mask")
        refw = np.fmax(refw, np.nan_to_num(_to_grid(frac, tr, crs, grid), nan=0.0))
    permanent = refw >= 0.5

    # Flood days per cell, and what the radar saw in each GN division on each date.
    flood_days = np.zeros_like(n_obs)
    days_inside = np.zeros(int(inside.sum()), dtype="uint16")
    ids = gn[inside]
    land = (ids > 0) & ~permanent[inside]
    size = int(gn.max()) + 1
    gn_rows, obs_rows = [], []
    for day, seen, wet in per_date:
        seen = np.unpackbits(seen, count=ids.size).astype(bool) & land
        wet = np.unpackbits(wet, count=ids.size).astype(bool) & land
        days_inside += wet.astype("uint16")
        n_seen = np.bincount(ids[seen], minlength=size)
        n_wet = np.bincount(ids[wet], minlength=size)
        obs_rows += [(day, g, int(n_seen[g]), int(n_wet[g])) for g in np.nonzero(n_seen)[0]]
        gn_rows += [{"date": day, "gn_id": int(g), "flooded_km2": n_wet[g] / 100} for g in np.nonzero(n_wet)[0]]
    flood_days[inside] = days_inside

    n_flood[permanent] = 0
    write_layer("gfm_n_obs", n_obs, grid, nodata=65535, dtype="uint16",
                description="Sentinel-1 scenes observing the cell (GFM, not excluded), 2015-2026")
    write_layer("gfm_n_flood", n_flood, grid, nodata=65535, dtype="uint16",
                description="Scenes in which GFM flagged the cell as flooded (permanent water removed)")
    write_layer("gfm_flood_days", flood_days, grid, nodata=65535, dtype="uint16",
                description="Distinct dates the cell was flooded (GFM)")
    write_layer("gfm_permanent_water", permanent.astype("uint8"), grid, nodata=255, dtype="uint8",
                description="GFM reference water mask (permanent/seasonal water bodies)")
    # small enough for GitHub; lets scripts/satellite_update.py add new passes without the full layers
    np.savez_compressed(REAL / "gn_land_cells.npz", gn=np.where(inside & ~permanent, gn, 0).astype("uint16"))

    import pandas as pd
    pd.DataFrame(scene_log).sort_values("dt").to_csv(REAL / "gfm_scene_log.csv", index=False)
    pd.DataFrame(gn_rows).to_csv(REAL / "gfm_gn_flood_events.csv", index=False)
    obs = pd.DataFrame(obs_rows, columns=["date", "gn_id", "observed_cells", "flooded_cells"])
    assert (obs["flooded_cells"] <= obs["observed_cells"]).all()
    obs.to_csv(REAL / "gfm_gn_observations.csv", index=False)
    ok = [s for s in scene_log if "error" not in s]
    print(f"done: {len(ok)} scenes ok, {len(scene_log) - len(ok)} failed, {len(per_date)} dates, "
          f"{time.time() - t0:.0f}s")
    sel = inside & ~permanent
    print(f"cells inside districts (excluding permanent water): {int(sel.sum()):,}")
    print(f"  ever flooded: {int(((n_flood > 0) & sel).sum()):,}   never observed: {int(((n_obs == 0) & sel).sum()):,}")
    print(f"  median observations per cell: {int(np.median(n_obs[sel]))}")


if __name__ == "__main__":
    main()
