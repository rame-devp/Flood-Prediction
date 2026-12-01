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
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    """Every GFM scene over the study area, 2015 to 29 Nov 2026 (fixed end so the dataset is reproducible)."""
    import geopandas as gpd
    from pystac_client import Client

    bbox = list(gpd.read_file(REAL / "districts.geojson").to_crs(4326).total_bounds)
    items = Client.open("https://stac.eodc.eu/api/v1").search(
        collections=["GFM"], bbox=bbox, datetime="2015-01-01/2026-11-29", limit=500).items()
    href = lambda i, k: i.assets[k].href if k in i.assets else None
    rows = [{"id": i.id, "dt": i.datetime.isoformat(), "tile": i.properties.get("Equi7Tile"),
             "flood": href(i, "ensemble_flood_extent"), "excl": href(i, "exclusion_mask"),
             "refw": href(i, "reference_water_mask"), "flooded_pixels": i.properties.get("flooded_pixels"),
             "version": i.properties.get("processing:version")} for i in items]
    path.write_text(json.dumps(rows))
    print(f"{len(rows)} GFM scenes listed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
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
    per_date: dict[str, np.ndarray] = {}         # date -> boolean flooded map (union of scenes)
    scene_log = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_scene, r, grid): r for r in rows}
        for k, fut in enumerate(as_completed(futures), 1):
            r = futures.pop(fut)   # pop frees the scene's arrays; keeping all 3,400 ran the runner out of memory
            try:
                observed, flooded = fut.result()
            except Exception as exc:  # keep going; record the failure
                scene_log.append({"id": r["id"], "dt": r["dt"], "error": str(exc)[:200]})
                continue
            n_obs += observed.astype("uint16")
            n_flood += flooded.astype("uint16")
            day = r["dt"][:10]
            per_date[day] = per_date.get(day, np.zeros_like(flooded)) | flooded
            scene_log.append({"id": r["id"], "dt": r["dt"], "tile": r["tile"],
                              "observed_km2": float((observed & inside).sum() / 100),
                              "flooded_km2": float((flooded & inside).sum() / 100)})
            if k % 100 == 0:
                print(f"{k}/{len(rows)} scenes, {time.time() - t0:.0f}s", flush=True)

    # Permanent water from the GFM reference water masks (all tiles/versions -> max).
    refw = np.zeros((grid["height"], grid["width"]), dtype="float32")
    for href in sorted({r["refw"] for r in rows if r.get("refw")}):
        p = download(href, CACHE / "refwater" / Path(href).name)
        _, frac, tr, crs = _window_fraction(p, grid, "mask")
        refw = np.fmax(refw, np.nan_to_num(_to_grid(frac, tr, crs, grid), nan=0.0))
    permanent = refw >= 0.5

    # Flood days per cell (a cell counts once per date even if several scenes saw it).
    flood_days = np.zeros_like(n_obs)
    gn_rows = []
    for day, fmap in sorted(per_date.items()):
        fmap = fmap & ~permanent
        flood_days += fmap.astype("uint16")
        inside_flood = fmap & inside
        if inside_flood.any():
            ids, counts = np.unique(gn[inside_flood], return_counts=True)
            for g, c in zip(ids, counts):
                if g > 0:
                    gn_rows.append({"date": day, "gn_id": int(g), "flooded_km2": c / 100})

    n_flood[permanent] = 0
    write_layer("gfm_n_obs", n_obs, grid, nodata=65535, dtype="uint16",
                description="Sentinel-1 scenes observing the cell (GFM, not excluded), 2015-2026")
    write_layer("gfm_n_flood", n_flood, grid, nodata=65535, dtype="uint16",
                description="Scenes in which GFM flagged the cell as flooded (permanent water removed)")
    write_layer("gfm_flood_days", flood_days, grid, nodata=65535, dtype="uint16",
                description="Distinct dates the cell was flooded (GFM)")
    write_layer("gfm_permanent_water", permanent.astype("uint8"), grid, nodata=255, dtype="uint8",
                description="GFM reference water mask (permanent/seasonal water bodies)")

    import pandas as pd
    pd.DataFrame(scene_log).sort_values("dt").to_csv(REAL / "gfm_scene_log.csv", index=False)
    pd.DataFrame(gn_rows).to_csv(REAL / "gfm_gn_flood_events.csv", index=False)
    ok = [s for s in scene_log if "error" not in s]
    print(f"done: {len(ok)} scenes ok, {len(scene_log) - len(ok)} failed, {len(per_date)} dates, "
          f"{time.time() - t0:.0f}s")
    sel = inside & ~permanent
    print(f"cells inside districts (excluding permanent water): {int(sel.sum()):,}")
    print(f"  ever flooded: {int(((n_flood > 0) & sel).sum()):,}   never observed: {int(((n_obs == 0) & sel).sum()):,}")
    print(f"  median observations per cell: {int(np.median(n_obs[sel]))}")


if __name__ == "__main__":
    main()
