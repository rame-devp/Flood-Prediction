"""Step 5: soil (SoilGrids 250 m) and long-term rainfall (CHIRPS monthly).

Sources
  SoilGrids 2.0 (ISRIC, Poggio et al. 2021), CC BY 4.0 - https://files.isric.org/soilgrids/latest/data/
  CHIRPS v2.0 monthly (Funk et al. 2015) - data/chc/chirps-monthly/*.tif, 2015-01 to 2026-09

Layers: clay_pct, sand_pct, silt_pct, soil_organic_carbon_gkg (0-30 cm means), soil_wrb_class,
        rain_mean_annual_mm, rain_mean_wettest_month_mm, rain_p95_month_mm, rain_nem_mean_mm
        (Oct-Jan north-east monsoon total, the main flood season in the East)
"""
from __future__ import annotations

import glob
import re

import numpy as np

from common import ROOT, load_grid, warp_to_grid, write_layer

SG = "/vsicurl/https://files.isric.org/soilgrids/latest/data/{prop}/{prop}_{depth}_mean.vrt"
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}     # thickness weights for a 0-30 cm mean


def soil(grid):
    # SoilGrids units: clay/sand/silt in g/kg, soc in dg/kg
    for prop, name, scale in [("clay", "clay_pct", 0.1), ("sand", "sand_pct", 0.1),
                              ("silt", "silt_pct", 0.1), ("soc", "soil_organic_carbon_gkg", 0.1)]:
        total, wsum = 0, 0
        for depth, w in DEPTHS.items():
            a = warp_to_grid(SG.format(prop=prop, depth=depth), grid, "bilinear")
            a[a <= 0] = np.nan
            total = total + np.nan_to_num(a) * w
            wsum = wsum + np.where(np.isnan(a), 0, w)
        with np.errstate(invalid="ignore"):
            write_layer(name, np.where(wsum > 0, total / wsum, np.nan) * scale, grid, nodata=np.nan,
                        description=f"SoilGrids 2.0 {prop}, 0-30 cm thickness-weighted mean")
        print("soil", name, "done", flush=True)
    wrb = warp_to_grid("/vsicurl/https://files.isric.org/soilgrids/latest/data/wrb/MostProbable.vrt",
                       grid, "nearest")
    write_layer("soil_wrb_class", np.nan_to_num(wrb, nan=255), grid, nodata=255, dtype="uint8",
                description="SoilGrids 2.0 most probable WRB reference soil group (class code)")


def rain(grid):
    files = sorted(glob.glob(str(ROOT / "data" / "chc" / "chirps-monthly" / "chirps-v2.0.*.tif*")))
    months, stack = [], []
    for f in files:
        m = re.search(r"(\d{4})\.(\d{2})\.tif(\.gz)?$", f)
        if not m:
            continue
        # download_chirps.py saves .tif.gz; GDAL reads them without unpacking (~8 GB unpacked)
        a = warp_to_grid("/vsigzip/" + f if f.endswith(".gz") else f, grid, "bilinear", src_nodata=-9999)
        a[a < 0] = np.nan
        months.append((int(m.group(1)), int(m.group(2))))
        stack.append(a)
    # a partial download would silently skew the rainfall statistics, so require every full year
    missing = sorted({(y, mm) for y in range(2015, 2026) for mm in range(1, 13)} - set(months))
    assert not missing, f"CHIRPS download incomplete: {len(missing)} months missing, e.g. {missing[:4]}"
    stack = np.stack(stack)
    years = np.array([y for y, _ in months])
    mon = np.array([mm for _, mm in months])
    full = [y for y in sorted(set(years)) if (years == y).sum() == 12]
    annual = np.stack([np.nansum(stack[years == y], axis=0) for y in full])
    wettest = np.stack([np.nanmax(stack[years == y], axis=0) for y in full])
    nem = []                                         # Oct-Dec of year y + Jan of y+1
    for y in full:
        sel = ((years == y) & np.isin(mon, [10, 11, 12])) | ((years == y + 1) & (mon == 1))
        if sel.sum() == 4:
            nem.append(np.nansum(stack[sel], axis=0))
    write_layer("rain_mean_annual_mm", annual.mean(0), grid, nodata=np.nan,
                description=f"CHIRPS mean annual rainfall {full[0]}-{full[-1]}")
    write_layer("rain_mean_wettest_month_mm", wettest.mean(0), grid, nodata=np.nan,
                description="CHIRPS mean of each year's wettest month")
    write_layer("rain_p95_month_mm", np.nanpercentile(stack, 95, axis=0), grid, nodata=np.nan,
                description="CHIRPS 95th percentile monthly rainfall 2015-2026")
    write_layer("rain_nem_mean_mm", np.mean(nem, axis=0), grid, nodata=np.nan,
                description="CHIRPS mean Oct-Jan (north-east monsoon) rainfall")
    print(f"rain: {len(months)} months, full years {full[0]}-{full[-1]}, NEM seasons {len(nem)}")


def main():
    grid = load_grid()
    rain(grid)
    soil(grid)


if __name__ == "__main__":
    main()
