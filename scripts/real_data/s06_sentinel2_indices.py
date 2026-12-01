"""Step 6: NDVI and NDWI from Sentinel-2 (dry-season 2023 median composite).

Source: Copernicus Sentinel-2 Level-2A surface reflectance (ESA), via the
Microsoft Planetary Computer STAC (free, anonymous access token).
Dry season (May-Oct 2023) so the indices describe the land, not a flood.
Clouds, shadows and snow are removed with the Scene Classification Layer (SCL).

Layers: ndvi = (B08 - B04)/(B08 + B04)
        ndwi = (B03 - B08)/(B03 + B08)        McFeeters (1996), open-water index
        mndwi_gao = (B08 - B11)/(B08 + B11)   Gao (1996), vegetation water content
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import rasterio
import requests
from pystac_client import Client
from rasterio.warp import Resampling, reproject

from common import CRS, load_grid, write_layer

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
PER_TILE = 6          # clearest scenes per MGRS tile
GOOD_SCL = {4, 5, 6, 7, 11}   # vegetation, bare, water, unclassified, snow-free... (no cloud/shadow)
GOOD_SCL.discard(11)


def to_grid(href, grid, resampling="average"):
    dst = np.full((grid["height"], grid["width"]), np.nan, "float32")
    # overview_level=2 reads the ~80 m overview (10 m bands) or ~160 m (20 m bands): fast and enough for 100 m
    with rasterio.open("/vsicurl/" + href, overview_level=1) as src:
        reproject(rasterio.band(src, 1), dst, dst_transform=grid["transform"], dst_crs=CRS,
                  src_nodata=0, dst_nodata=np.nan, resampling=getattr(Resampling, resampling))
    return dst


def main():
    grid = load_grid()
    token = requests.get(TOKEN_URL, timeout=60).json()["token"]
    cat = Client.open(STAC)
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=[80.755, 6.511, 81.879, 8.988],
                            datetime="2023-05-01/2023-10-31", query={"eo:cloud_cover": {"lt": 20}},
                            limit=500).items())
    by_tile = defaultdict(list)
    for it in items:
        by_tile[it.properties["s2:mgrs_tile"]].append(it)
    chosen = [it for t in by_tile.values() for it in sorted(t, key=lambda i: i.properties["eo:cloud_cover"])[:PER_TILE]]
    print(f"{len(items)} candidate scenes; using {len(chosen)} across {len(by_tile)} tiles", flush=True)

    ndvi_s, ndwi_s, gao_s = [], [], []
    for k, it in enumerate(chosen, 1):
        sign = lambda key: it.assets[key].href + "?" + token
        try:
            scl = to_grid(sign("SCL"), grid, "nearest")
            b3, b4, b8, b11 = (to_grid(sign(b), grid) for b in ("B03", "B04", "B08", "B11"))
        except Exception as exc:
            print("  skip", it.id, str(exc)[:80], flush=True)
            continue
        ok = np.isin(scl, list(GOOD_SCL))
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = np.where(ok, (b8 - b4) / (b8 + b4), np.nan)
            ndwi = np.where(ok, (b3 - b8) / (b3 + b8), np.nan)
            gao = np.where(ok, (b8 - b11) / (b8 + b11), np.nan)
        ndvi_s.append(ndvi.astype("float32")); ndwi_s.append(ndwi.astype("float32")); gao_s.append(gao.astype("float32"))
        print(f"  {k}/{len(chosen)} {it.id} clear cells {int(ok.sum()):,}", flush=True)

    for name, stack, desc in [("ndvi", ndvi_s, "NDVI (B08-B04)/(B08+B04)"),
                              ("ndwi", ndwi_s, "NDWI McFeeters (B03-B08)/(B03+B08)"),
                              ("ndwi_gao", gao_s, "NDWI Gao (B08-B11)/(B08+B11)")]:
        arr = np.nanmedian(np.stack(stack), axis=0)
        write_layer(name, arr, grid, nodata=np.nan,
                    description=f"Sentinel-2 L2A dry-season 2023 median {desc}; clouds removed with SCL")
    print("indices written; cells with a value:", int(np.isfinite(arr).sum()))


if __name__ == "__main__":
    main()
