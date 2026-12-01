"""Step 0: study area, GN divisions and the common 100 m grid.

Source: Survey Department of Sri Lanka administrative boundaries (COD-AB),
HDX dataset cod-ab-lka, CC BY-IGO.
"""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import from_origin

from common import CRS, DISTRICTS, GRID_FILE, RAW, REAL, RES, download, write_layer

BND = RAW / "boundaries"
BND_URL = ("https://data.humdata.org/dataset/0bedcaf3-88cd-4591-b9d5-5d3220e26abf/resource/"
           "ac173fa4-dd42-4be4-aaed-a2e445525865/download/lka_admin_boundaries.geojson.zip")


def main() -> None:
    if not (BND / "lka_admin4.geojson").exists():
        import zipfile
        zipfile.ZipFile(download(BND_URL, BND / "lka_admin_boundaries.geojson.zip", timeout=900)).extractall(BND)
    adm2 = gpd.read_file(BND / "lka_admin2.geojson")
    districts = adm2[adm2["adm2_name"].isin(DISTRICTS)][["adm2_name", "adm2_pcode", "geometry"]]
    assert sorted(districts["adm2_name"]) == sorted(DISTRICTS), districts["adm2_name"].tolist()
    districts = districts.to_crs(CRS)
    districts.to_file(REAL / "districts.geojson", driver="GeoJSON")

    adm3 = gpd.read_file(BND / "lka_admin3.geojson")
    ds = adm3[adm3["adm2_name"].isin(DISTRICTS)]
    ds = ds[["adm3_name", "adm3_pcode", "adm2_name", "geometry"]].to_crs(CRS)
    ds.to_file(REAL / "ds_divisions.geojson", driver="GeoJSON")

    adm4 = gpd.read_file(BND / "lka_admin4.geojson", bbox=tuple(adm2[adm2["adm2_name"].isin(DISTRICTS)].total_bounds))
    gn = adm4[adm4["adm2_name"].isin(DISTRICTS)]
    gn = gn[["adm4_name", "adm4_pcode", "adm3_name", "adm3_pcode", "adm2_name", "geometry"]].to_crs(CRS)
    gn = gn.reset_index(drop=True)
    gn["gn_id"] = np.arange(1, len(gn) + 1, dtype="int32")
    gn.to_file(REAL / "gn_divisions.geojson", driver="GeoJSON")

    # Grid snapped to whole 100 m, padded by 1 km.
    minx, miny, maxx, maxy = districts.total_bounds
    minx = np.floor(minx / RES) * RES - 1000
    maxy = np.ceil(maxy / RES) * RES + 1000
    maxx = np.ceil(maxx / RES) * RES + 1000
    miny = np.floor(miny / RES) * RES - 1000
    width = int(round((maxx - minx) / RES))
    height = int(round((maxy - miny) / RES))
    transform = from_origin(minx, maxy, RES, RES)
    grid = {"crs": CRS, "res": RES, "width": width, "height": height,
            "transform": list(transform)[:6], "bounds": [minx, miny, maxx, maxy]}
    GRID_FILE.write_text(json.dumps(grid, indent=2))
    grid["transform"] = transform

    codes = {name: i + 1 for i, name in enumerate(DISTRICTS)}
    district_id = features.rasterize(
        ((geom, codes[name]) for geom, name in zip(districts.geometry, districts["adm2_name"])),
        out_shape=(height, width), transform=transform, fill=0, dtype="uint8")
    write_layer("district_id", district_id, grid, nodata=0, dtype="uint8",
                description=json.dumps(codes))
    gn_id = features.rasterize(((g, i) for g, i in zip(gn.geometry, gn["gn_id"])),
                               out_shape=(height, width), transform=transform, fill=0, dtype="int32")
    write_layer("gn_id", gn_id, grid, nodata=0, dtype="int32")

    land = district_id > 0
    print(f"districts: {list(districts['adm2_name'])}")
    print(f"DS divisions: {len(ds)}, GN divisions: {len(gn)}")
    print(f"grid {width} x {height} cells at {RES:.0f} m; cells inside districts: {int(land.sum()):,} "
          f"(~{land.sum() * RES * RES / 1e6:,.0f} km2)")
    print("district areas (km2, official):", adm2[adm2['adm2_name'].isin(DISTRICTS)][['adm2_name', 'area_sqkm']].to_dict('records'))


if __name__ == "__main__":
    main()
