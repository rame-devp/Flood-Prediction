"""Add Sentinel-1 flood pictures newer than the main record to data/live/satellite_passes.csv.

Runs by itself before every live forecast (scripts/live_forecast.py). Same source and
same rules as scripts/real_data/s01_gfm_flood.py: Copernicus GFM, 100 m cells,
excluded areas and permanent water removed.

Usage:  .venv\\Scripts\\python.exe scripts\\satellite_update.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path
from urllib.parse import urlencode

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "real_data")]

from core.hybrid import PASSES_CSV, RECORD_CSV  # noqa: E402

STAC = "https://stac.eodc.eu/api/v1/search?"
CELLS = ROOT / "data" / "real" / "gn_land_cells.npz"  # GN id of every 100 m land cell, 0 elsewhere


def list_scenes(start: date, bounds: tuple) -> list[dict]:
    url = STAC + urlencode({"collections": "GFM", "limit": 500, "bbox": ",".join(f"{v:.4f}" for v in bounds),
                            "datetime": f"{start}T00:00:00Z/{date.today()}T23:59:59Z"})
    reply = httpx.get(url, timeout=60)
    reply.raise_for_status()
    link = lambda f, name: f["assets"].get(name, {}).get("href")
    scenes = [{"dt": f["properties"]["datetime"], "flood": link(f, "ensemble_flood_extent"),
               "excl": link(f, "exclusion_mask")} for f in reply.json()["features"]]
    return sorted((s for s in scenes if s["flood"]), key=lambda s: s["dt"])


def update() -> pd.DataFrame:
    """Download what is new and return every pass after the main record."""
    from common import CRS, load_grid
    from rasterio.warp import transform_bounds
    from s01_gfm_flood import process_scene

    saved = pd.read_csv(PASSES_CSV) if PASSES_CSV.exists() else pd.DataFrame(
        columns=["date", "gn_id", "observed_cells", "flooded_cells", "scenes"])
    last = date.fromisoformat(pd.read_csv(RECORD_CSV, usecols=["date"])["date"].max())
    grid = load_grid()
    ids = np.load(CELLS)["gn"]
    scenes = list_scenes(last + timedelta(days=1), transform_bounds(CRS, 4326, *grid["bounds"]))
    for day, group in groupby(scenes, key=lambda s: s["dt"][:10]):
        group = list(group)
        # a day's later scenes can arrive after its first ones, so compare the count, not just the date
        if (saved.loc[saved["date"] == day, "scenes"] == len(group)).any():
            continue
        seen, wet = np.zeros(ids.shape, bool), np.zeros(ids.shape, bool)
        with ThreadPoolExecutor(8) as pool:
            for observed, flooded in pool.map(lambda s: process_scene(s, grid), group):
                seen |= observed
                wet |= flooded
        n_seen = np.bincount(ids[seen & (ids > 0)], minlength=int(ids.max()) + 1)
        n_wet = np.bincount(ids[wet & (ids > 0)], minlength=len(n_seen))
        villages = np.nonzero(n_seen)[0] if n_seen.any() else np.array([0])  # an empty row remembers a pass beside our villages
        new = pd.DataFrame({"date": day, "gn_id": villages, "observed_cells": n_seen[villages],
                            "flooded_cells": n_wet[villages], "scenes": len(group)})
        saved = pd.concat([saved[saved["date"] != day], new]).sort_values(["date", "gn_id"])
        PASSES_CSV.parent.mkdir(parents=True, exist_ok=True)
        saved.to_csv(PASSES_CSV, index=False)
        print(f"satellite pass {day}: {len(group)} scenes, {n_wet.sum() / 100:.1f} km2 flooded", flush=True)
    return saved


if __name__ == "__main__":
    passes = update()
    print(json.dumps({"passes_after_record": sorted(set(passes["date"]))}))
