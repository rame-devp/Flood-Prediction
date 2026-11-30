"""Shared settings for the real-data pipeline.

Every layer in data/real/ is aligned to one 100 m grid in UTM zone 44N, which
covers the three study districts (Ampara, Batticaloa, Trincomalee).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data" / "real"
RAW = REAL / "raw"
LAYERS = REAL / "layers"          # one GeoTIFF per factor, all on the common grid
OUT = REAL                         # final tables live directly in data/real/

DISTRICTS = ["Ampara", "Batticaloa", "Trincomalee"]
CRS = "EPSG:32644"                 # WGS 84 / UTM zone 44N (metres)
RES = 100.0                        # grid cell size in metres
GRID_FILE = REAL / "grid.json"

for folder in (REAL, RAW, LAYERS):
    folder.mkdir(parents=True, exist_ok=True)


def load_grid() -> dict:
    """Grid definition written by 00_study_area.py."""
    grid = json.loads(GRID_FILE.read_text())
    from affine import Affine

    grid["transform"] = Affine(*grid["transform"])
    return grid


def write_layer(name: str, array: np.ndarray, grid: dict, nodata: float, dtype: str = "float32",
                description: str = "") -> Path:
    """Write one factor layer on the common grid."""
    import rasterio

    path = LAYERS / f"{name}.tif"
    profile = {
        "driver": "GTiff", "height": grid["height"], "width": grid["width"], "count": 1,
        "dtype": dtype, "crs": CRS, "transform": grid["transform"], "nodata": nodata,
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)
        if description:
            dst.update_tags(description=description)
    return path


def read_layer(name: str) -> np.ndarray:
    import rasterio

    with rasterio.open(LAYERS / f"{name}.tif") as src:
        arr = src.read(1).astype("float32")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    return arr


def warp_to_grid(src_path, grid: dict, resampling: str = "average", band: int = 1,
                 src_nodata=None, dst_dtype="float32") -> np.ndarray:
    """Reproject any raster (local path or URL) onto the common grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    dst = np.full((grid["height"], grid["width"]), np.nan, dtype=dst_dtype)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, band),
            destination=dst,
            src_nodata=src_nodata if src_nodata is not None else src.nodata,
            dst_transform=grid["transform"], dst_crs=CRS, dst_nodata=np.nan,
            resampling=getattr(Resampling, resampling),
        )
    return dst


def download(url: str, dest: Path, timeout: int = 300, retries: int = 4) -> Path:
    """Download once; reuse the local copy afterwards."""
    import time

    import requests

    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout,
                              headers={"User-Agent": "FloodGuard-research/1.0"}) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                tmp.replace(dest)
            return dest
        except Exception as exc:  # network hiccups are common; retry
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last}")
