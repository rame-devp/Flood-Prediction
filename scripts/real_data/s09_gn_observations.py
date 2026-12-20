"""Step 9: which GN divisions the radar saw, and flooded, on every date.

s01 only keeps flooded GN-dates, so a date without a row could mean "dry" or "not
looked at". The hybrid model needs to tell those apart. Reuses s01's scene reader
and needs the s00/s01 layers (district_id, gn_id, gfm_permanent_water).

Output: data/real/gfm_gn_observations.csv (date, gn_id, observed_cells, flooded_cells)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

import numpy as np
import pandas as pd

from common import RAW, REAL, load_grid, read_layer
from s01_gfm_flood import list_scenes, process_scene

WORKERS = 16


def main() -> None:
    grid = load_grid()
    path = RAW / "gfm_items.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        list_scenes(path)
    rows = sorted((r for r in json.loads(path.read_text()) if r["flood"]), key=lambda r: r["dt"])
    gn = np.nan_to_num(read_layer("gn_id")).astype("int32")
    land = (gn > 0) & (np.nan_to_num(read_layer("gfm_permanent_water")) != 1)
    n = int(gn.max()) + 1

    out, failed = [], 0

    def safe(r):
        try:
            return process_scene(r, grid)
        except Exception as exc:
            print(f"  failed {r['id']}: {str(exc)[:120]}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for k, (day, group) in enumerate(groupby(rows, key=lambda r: r["dt"][:10]), 1):
            observed = np.zeros(gn.shape, bool)
            flooded = np.zeros(gn.shape, bool)
            for res in pool.map(safe, list(group)):   # one date at a time keeps memory flat
                if res is None:
                    failed += 1
                    continue
                observed |= res[0]
                flooded |= res[1]
            obs = np.bincount(gn[observed & land], minlength=n)
            fl = np.bincount(gn[flooded & land], minlength=n)
            out += [(day, g, int(obs[g]), int(fl[g])) for g in np.nonzero(obs)[0]]
            if k % 100 == 0:
                print(f"{k} dates", flush=True)

    assert failed <= 0.01 * len(rows), f"{failed} of {len(rows)} scenes failed"
    df = pd.DataFrame(out, columns=["date", "gn_id", "observed_cells", "flooded_cells"])
    assert (df["flooded_cells"] <= df["observed_cells"]).all()
    df.to_csv(REAL / "gfm_gn_observations.csv", index=False)
    print(f"{len(df):,} GN-date observations, {df['date'].nunique()} dates, {failed} failed scenes")


if __name__ == "__main__":
    main()
