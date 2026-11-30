"""Step 3: land cover (ESA WorldCover 2021) and population (WorldPop 2024).

Sources
  ESA WorldCover 10 m v200 (2021), CC BY 4.0 - https://esa-worldcover.org
  WorldPop Global2 R2025A, constrained 100 m, Sri Lanka 2024, CC BY 4.0 - doi:10.5258/SOTON/WP00839

Layers: landcover_class (majority WorldCover class), built_up_pct, cropland_pct,
tree_pct, water_pct, wetland_pct, population_density_per_km2
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds

from common import CRS, RAW, download, load_grid, write_layer

WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
WC_TILES = ["N06E078", "N06E081"]
WP_URL = ("https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2024/LKA/v1/100m/constrained/"
          "lka_pop_2024_CN_100m_R2025A_v1.tif")
CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built_up", 60: "bare",
           70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
FACTOR = 10   # 10 m -> ~100 m before reprojecting


def worldcover(grid):
    from rasterio.warp import transform_bounds

    H, W = grid["height"], grid["width"]
    sums = {c: np.zeros((H, W), "float32") for c in CLASSES}
    weight = np.zeros((H, W), "float32")
    for tile in WC_TILES:
        path = download(WC_URL.format(tile=tile), RAW / "worldcover" / f"{tile}.tif", timeout=900)
        with rasterio.open(path) as src:
            bounds = transform_bounds(CRS, src.crs, *grid["bounds"])
            win = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, src.width, src.height))
            col0, row0 = int(win.col_off), int(win.row_off)
            ncols = int(win.width) // FACTOR * FACTOR
            for r in range(row0, row0 + int(win.height) // FACTOR * FACTOR, 2000):
                nrows = min(2000, row0 + int(win.height) // FACTOR * FACTOR - r)
                block = src.read(1, window=Window(col0, r, ncols, nrows))
                tr = src.window_transform(Window(col0, r, ncols, nrows))
                tr = tr * tr.scale(FACTOR)
                h, w = nrows // FACTOR, ncols // FACTOR
                valid = (block > 0).reshape(h, FACTOR, w, FACTOR).mean(axis=(1, 3)).astype("float32")
                dst_w = np.zeros((H, W), "float32")
                reproject(valid, dst_w, src_transform=tr, src_crs=src.crs, dst_transform=grid["transform"],
                          dst_crs=CRS, src_nodata=None, dst_nodata=0, resampling=Resampling.bilinear)
                weight += dst_w
                for c in CLASSES:
                    frac = (block == c).reshape(h, FACTOR, w, FACTOR).mean(axis=(1, 3)).astype("float32")
                    dst = np.zeros((H, W), "float32")
                    reproject(frac, dst, src_transform=tr, src_crs=src.crs, dst_transform=grid["transform"],
                              dst_crs=CRS, src_nodata=None, dst_nodata=0, resampling=Resampling.bilinear)
                    sums[c] += dst
        print("worldcover tile done:", tile, flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        fracs = {c: np.where(weight > 0, s / weight, np.nan) for c, s in sums.items()}
    stack = np.stack([np.nan_to_num(fracs[c], nan=-1) for c in CLASSES])
    majority = np.array(list(CLASSES))[np.argmax(stack, axis=0)].astype("uint8")
    majority[weight <= 0] = 0
    write_layer("landcover_class", majority, grid, nodata=0, dtype="uint8",
                description="Majority ESA WorldCover 2021 class: " + str(CLASSES))
    for code, name in [(50, "built_up"), (40, "cropland"), (10, "tree"), (80, "water"), (90, "wetland")]:
        write_layer(f"{name}_pct", fracs[code] * 100, grid, nodata=np.nan,
                    description=f"% of cell classed {name} in ESA WorldCover 2021")


def worldpop(grid):
    path = download(WP_URL, RAW / "worldpop" / "lka_pop_2024_CN_100m_R2025A_v1.tif", timeout=900)
    people = np.zeros((grid["height"], grid["width"]), "float32")
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), people, dst_transform=grid["transform"], dst_crs=CRS,
                  src_nodata=src.nodata, dst_nodata=0, resampling=Resampling.sum)
    area_km2 = grid["res"] ** 2 / 1e6
    write_layer("population_density_per_km2", people / area_km2, grid, nodata=np.nan,
                description="WorldPop 2024 constrained (R2025A) people per km2")
    print("population in grid:", f"{people.sum():,.0f}")


def main():
    grid = load_grid()
    worldpop(grid)
    worldcover(grid)


if __name__ == "__main__":
    main()
