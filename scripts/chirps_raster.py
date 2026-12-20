"""Read CHIRPS monthly GeoTIFFs at the town coordinates."""

from __future__ import annotations

import gzip
import math
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = PROJECT_ROOT / "data" / "chc" / "chirps-monthly"
NODATA_VALUE = -9999.0


def pixel_indices(
    latitudes: Sequence[float],
    longitudes: Sequence[float],
    *,
    width: int,
    height: int,
    pixel_width: float,
    pixel_height: float,
    west: float,
    north: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map EPSG:4326 coordinates to pixel rows/columns for north-up grids."""
    latitude = np.asarray(latitudes, dtype=np.float64)
    longitude = np.asarray(longitudes, dtype=np.float64)
    if latitude.shape != longitude.shape:
        raise ValueError("Latitude and longitude arrays must have equal shapes.")
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("Coordinates must be finite.")
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError("Pixel dimensions must be positive.")

    columns = np.floor((longitude - west) / pixel_width).astype(np.int64)
    rows = np.floor((north - latitude) / pixel_height).astype(np.int64)
    if (
        np.any(columns < 0)
        or np.any(columns >= width)
        or np.any(rows < 0)
        or np.any(rows >= height)
    ):
        raise ValueError("At least one coordinate falls outside the CHIRPS raster.")
    return rows, columns


def _require_tag(page, tag_id: int):
    tag = page.tags.get(tag_id)
    if tag is None:
        raise ValueError(f"CHIRPS GeoTIFF is missing required tag {tag_id}.")
    return tag.value


def _validate_geotiff(page) -> tuple[int, int, float, float, float, float]:
    width = int(_require_tag(page, 256))
    height = int(_require_tag(page, 257))
    bits_per_sample = int(_require_tag(page, 258))
    compression = int(_require_tag(page, 259))
    pixel_scale = _require_tag(page, 33550)
    tiepoint = _require_tag(page, 33922)
    geo_keys = _require_tag(page, 34735)

    if page.dtype != np.dtype("float32") or bits_per_sample != 32:
        raise ValueError(
            f"Expected a 32-bit float CHIRPS raster, found {page.dtype}."
        )
    if compression != 1:
        raise ValueError(
            f"Expected the inspected uncompressed GeoTIFF layout; "
            f"found TIFF compression code {compression}."
        )
    if width != 7200 or height != 2000:
        raise ValueError(
            f"Unexpected CHIRPS dimensions: {width}x{height}; expected 7200x2000."
        )
    if len(pixel_scale) < 2 or len(tiepoint) < 6:
        raise ValueError("CHIRPS georeferencing tags have an invalid shape.")

    pixel_width = float(pixel_scale[0])
    pixel_height = float(pixel_scale[1])
    west = float(tiepoint[3])
    north = float(tiepoint[4])
    if not math.isclose(pixel_width, 0.05, abs_tol=1e-6) or not math.isclose(
        pixel_height, 0.05, abs_tol=1e-6
    ):
        raise ValueError("Unexpected CHIRPS pixel resolution; expected 0.05 degrees.")

    keys = tuple(int(value) for value in geo_keys)
    if len(keys) < 4:
        raise ValueError("CHIRPS GeoKeyDirectoryTag is malformed.")
    key_count = keys[3]
    geographic_epsg = None
    for index in range(key_count):
        offset = 4 + index * 4
        if offset + 3 >= len(keys):
            raise ValueError("CHIRPS GeoKeyDirectoryTag is truncated.")
        key_id, location, count, value_offset = keys[offset : offset + 4]
        if key_id == 2048 and location == 0 and count == 1:
            geographic_epsg = value_offset
            break
    if geographic_epsg != 4326:
        raise ValueError(
            f"Expected CHIRPS coordinates in EPSG:4326, found {geographic_epsg}."
        )

    return width, height, pixel_width, pixel_height, west, north


def sample_monthly_raster(raster_path: Path, rows: pd.DataFrame) -> np.ndarray:
    """Sample coordinates from one externally gzipped monthly CHIRPS GeoTIFF."""
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError(
            "CHIRPS extraction requires tifffile. Install it with "
            ".venv\\Scripts\\python.exe -m pip install -r requirements-chirps.txt"
        ) from exc

    if not raster_path.is_file():
        raise FileNotFoundError(f"CHIRPS monthly raster not found: {raster_path}")

    with tempfile.TemporaryDirectory(prefix="chirps-sample-") as temp_dir:
        unpacked_path = Path(temp_dir) / raster_path.name.removesuffix(".gz")
        with gzip.open(raster_path, "rb") as compressed, unpacked_path.open("wb") as raw:
            shutil.copyfileobj(compressed, raw, length=1024 * 1024)

        with tifffile.TiffFile(unpacked_path) as tif:
            if len(tif.pages) != 1:
                raise ValueError(
                    f"Expected one raster page in {raster_path.name}, found {len(tif.pages)}."
                )
            page = tif.pages[0]
            width, height, dx, dy, west, north = _validate_geotiff(page)
            pixel_rows, pixel_columns = pixel_indices(
                rows["latitude"].to_numpy(),
                rows["longitude"].to_numpy(),
                width=width,
                height=height,
                pixel_width=dx,
                pixel_height=dy,
                west=west,
                north=north,
            )

        raster = tifffile.memmap(unpacked_path, mode="r")
        try:
            values = np.asarray(raster[pixel_rows, pixel_columns], dtype=np.float64)
        finally:
            del raster

    nodata = values == NODATA_VALUE
    invalid = ~np.isfinite(values) | ((values < 0) & ~nodata)
    if invalid.any():
        bad_rows = rows.index[invalid].tolist()[:10]
        raise ValueError(
            f"Invalid CHIRPS values in {raster_path.name}; "
            f"dataset row indices include {bad_rows}."
        )
    values[nodata] = np.nan
    return values
