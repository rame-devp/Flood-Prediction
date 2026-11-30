"""Step 2: terrain factors from the Copernicus DEM GLO-30.

Source: Copernicus DEM GLO-30 (ESA / Airbus), 30 m, free licence,
public COGs at https://copernicus-dem-30m.s3.amazonaws.com
Note: it is a surface model (includes trees and buildings).

Layers written on the common 100 m grid:
  elevation_m, slope_deg, aspect_sin, aspect_cos, plan_curvature, profile_curvature,
  tri, twi, sti, flow_accumulation_km2, hand_m (height above nearest drainage),
  distance_to_drainage_m
Slope, curvature and TRI are computed at 30 m and averaged to 100 m (keeps the
fine detail); the flow-routing layers (TWI, STI, HAND) are computed on the 100 m DEM.
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from common import CRS, RAW, download, load_grid, write_layer

CACHE = RAW / "copdem"
TILE_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/"
            "Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif")


def fetch_tiles():
    paths = []
    for lat in (6, 7, 8):
        for lon in (80, 81):
            name = f"N{lat:02d}", f"E{lon:03d}"
            url = TILE_URL.format(lat=name[0], lon=name[1])
            try:
                paths.append(download(url, CACHE / f"{name[0]}{name[1]}.tif"))
            except RuntimeError as exc:   # sea-only tiles do not exist
                print("skip", name, str(exc)[:80])
    return paths


def dem_on(transform, width, height, mosaic, mosaic_tr, src_crs):
    out = np.full((height, width), np.nan, dtype="float32")
    reproject(mosaic, out, src_transform=mosaic_tr, src_crs=src_crs, dst_transform=transform,
              dst_crs=CRS, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def horn(z, res):
    """Slope (deg), aspect, curvature and TRI from a 3x3 window."""
    zp = np.pad(z, 1, mode="edge")
    a, b, c = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    d, e, f = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    g, h, i = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * res)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * res)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = np.arctan2(dzdx, -dzdy)                       # radians, 0 = north
    # Zevenbergen & Thorne (1987) curvatures
    D = ((d + f) / 2 - e) / res ** 2
    E = ((b + h) / 2 - e) / res ** 2
    F = (-a + c + g - i) / (4 * res ** 2)
    G = (-d + f) / (2 * res)
    H = (b - h) / (2 * res)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = G ** 2 + H ** 2
        profile = np.where(denom > 0, -2 * (D * G ** 2 + E * H ** 2 + F * G * H) / denom, 0.0)
        plan = np.where(denom > 0, 2 * (D * H ** 2 + E * G ** 2 - F * G * H) / denom, 0.0)
    tri = (np.abs(a - e) + np.abs(b - e) + np.abs(c - e) + np.abs(d - e) +
           np.abs(f - e) + np.abs(g - e) + np.abs(h - e) + np.abs(i - e)) / 8
    return slope, aspect, plan, profile, tri


def block_mean(arr, factor_rows, factor_cols, height, width):
    return arr[: height * factor_rows, : width * factor_cols].reshape(
        height, factor_rows, width, factor_cols).mean(axis=(1, 3))


def main() -> None:
    grid = load_grid()
    tiles = fetch_tiles()
    srcs = [rasterio.open(p) for p in tiles]
    mosaic, mtr = merge(srcs, nodata=np.nan, dtype="float32")
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()
    mosaic = mosaic[0]
    mosaic[mosaic < -100] = np.nan
    print("DEM tiles:", [p.name for p in tiles])

    # --- 30 m derivatives, then averaged to 100 m (30 m x 10/3 is not integral, so use 25 m x 4) ---
    fine_res = 25.0
    minx, miny, maxx, maxy = grid["bounds"]
    fw, fh = grid["width"] * 4, grid["height"] * 4
    fine_tr = from_origin(minx, maxy, fine_res, fine_res)
    z25 = dem_on(fine_tr, fw, fh, mosaic, mtr, src_crs)
    slope, aspect, plan, profile, tri = horn(np.where(np.isnan(z25), np.nanmean(z25), z25), fine_res)
    nanmask = np.isnan(z25)
    for arr in (slope, plan, profile, tri):
        arr[nanmask] = np.nan
    H, W = grid["height"], grid["width"]
    write_layer("slope_deg", block_mean(slope, 4, 4, H, W), grid, nodata=np.nan,
                description="Mean slope (degrees), Horn method on 25 m resampled Copernicus DEM")
    write_layer("aspect_sin", block_mean(np.where(nanmask, np.nan, np.sin(aspect)), 4, 4, H, W), grid, nodata=np.nan)
    write_layer("aspect_cos", block_mean(np.where(nanmask, np.nan, np.cos(aspect)), 4, 4, H, W), grid, nodata=np.nan)
    write_layer("plan_curvature", block_mean(plan, 4, 4, H, W), grid, nodata=np.nan,
                description="Plan curvature (1/m), Zevenbergen-Thorne")
    write_layer("profile_curvature", block_mean(profile, 4, 4, H, W), grid, nodata=np.nan)
    write_layer("tri", block_mean(tri, 4, 4, H, W), grid, nodata=np.nan,
                description="Terrain Ruggedness Index (Riley et al. 1999), metres")
    del z25, slope, aspect, plan, profile, tri

    # --- 100 m DEM for elevation and flow routing ---
    z = dem_on(grid["transform"], W, H, mosaic, mtr, src_crs)
    write_layer("elevation_m", z, grid, nodata=np.nan, description="Copernicus DEM GLO-30, mean to 100 m")

    if not hasattr(np, "in1d"):          # pysheds 0.5 still calls np.in1d (removed in numpy 2.4)
        np.in1d = np.isin
    from pysheds.grid import Grid
    from pysheds.view import Raster, ViewFinder

    sea = np.isnan(z)
    zf = np.where(sea, -10.0, z).astype("float64")   # sea as a low sink so rivers drain out
    import pyproj

    vf = ViewFinder(affine=grid["transform"], shape=zf.shape, crs=pyproj.Proj(CRS), nodata=-9999.0)
    dem = Raster(zf, viewfinder=vf)
    pg = Grid.from_raster(dem)
    filled = pg.fill_depressions(pg.fill_pits(dem))
    inflated = pg.resolve_flats(filled)
    fdir = pg.flowdir(inflated)
    acc = pg.accumulation(fdir)                           # number of upstream cells
    acc = np.asarray(acc, dtype="float64")
    cell_area = grid["res"] ** 2
    write_layer("flow_accumulation_km2", np.where(sea, np.nan, acc * cell_area / 1e6), grid,
                nodata=np.nan, description="Upstream drainage area (km2), D8 on 100 m DEM")

    slope100, *_ = horn(np.where(sea, np.nanmean(z), z), grid["res"])
    beta = np.radians(np.clip(slope100, 0.1, None))     # avoid tan(0)
    sca = (acc * cell_area) / grid["res"]                # specific catchment area (m)
    twi = np.log(sca / np.tan(beta))
    sti = (sca / 22.13) ** 0.6 * (np.sin(beta) / 0.0896) ** 1.3
    write_layer("twi", np.where(sea, np.nan, twi), grid, nodata=np.nan,
                description="Topographic Wetness Index ln(a/tan b) (Beven & Kirkby 1979)")
    write_layer("sti", np.where(sea, np.nan, sti), grid, nodata=np.nan,
                description="Sediment Transport Index (Moore & Burch 1986)")

    streams = acc * cell_area / 1e6 >= 5.0               # drainage lines: >= 5 km2 upstream
    hand = pg.compute_hand(fdir, inflated, Raster(streams, viewfinder=fdir.viewfinder))
    hand = np.asarray(hand, dtype="float32")
    write_layer("hand_m", np.where(sea, np.nan, np.clip(hand, 0, None)), grid, nodata=np.nan,
                description="Height Above Nearest Drainage (m), drainage = >=5 km2 upstream")
    dist = ndimage.distance_transform_edt(~streams) * grid["res"]
    write_layer("distance_to_drainage_m", np.where(sea, np.nan, dist), grid, nodata=np.nan,
                description="Straight-line distance to the nearest DEM drainage line (m)")
    print("terrain layers written; elevation range", float(np.nanmin(z)), float(np.nanmax(z)))


if __name__ == "__main__":
    main()
