# FloodGuard real dataset: data card

**Study area:** Ampara, Batticaloa and Trincomalee districts, Eastern Sri Lanka
(official Survey Department boundaries; 9,640 km², 44 DS divisions, 1,101 GN divisions).

**Unit:** one row = one 100 m × 100 m place (grid in WGS 84 / UTM zone 44N, EPSG:32644).

**Synthetic rows:** none. Every value below is measured, observed by satellite, or
computed from those measurements. The old Kaggle file (`eastern_sl_flood_data.csv`,
all rows `is_synthetic = True`) is not used.

Rebuild everything with the scripts in `scripts/real_data/` (s00 → s07).

## Labels: where floods actually happened

| Column | Meaning | Source |
|---|---|---|
| `flood_days` | Number of distinct dates the place was seen flooded, 2015–2026 | Copernicus Global Flood Monitoring (GFM), ensemble flood extent from every Sentinel-1 radar pass, 20 m. 3,423 scenes on 971 dates, 11 Jan 2015 – 28 Nov 2026. CC BY 4.0 |
| `gfm_observations` | Number of radar scenes that observed the place (not in GFM's exclusion mask) | same |
| `ever_flooded` | 1 if `flood_days > 0` | derived |
| `severity` | **Low** = never seen flooded; **Medium** = flooded on 1…k dates; **High** = flooded on more than k dates (k = median `flood_days` of flooded places, see `dataset_summary.json`) | derived |

Rules: permanent water (GFM reference water mask: rivers, lagoons, tanks) is removed;
places observed fewer than 30 times are dropped; a 100 m place counts as flooded on a
scene when at least half of it is flagged flooded.

## Factors (model inputs)

| Group | Columns | Source (licence) |
|---|---|---|
| Terrain | `elevation_m`, `slope_deg`, `aspect_sin`, `aspect_cos`, `plan_curvature`, `profile_curvature`, `tri`, `twi`, `sti`, `flow_accumulation_km2`, `hand_m`, `distance_to_drainage_m` | Copernicus DEM GLO-30, 30 m (ESA/Airbus, free licence). Slope/curvature/TRI at 25 m then averaged; TWI, STI, HAND and drainage from D8 flow routing on the 100 m DEM |
| Rainfall | `rain_mean_annual_mm`, `rain_mean_wettest_month_mm`, `rain_p95_month_mm`, `rain_nem_mean_mm` | CHIRPS v2.0 monthly, Jan 2015 to the latest published month (UCSB Climate Hazards Center) |
| Land cover | `landcover_class`, `built_up_pct`, `cropland_pct`, `tree_pct`, `wetland_pct` (`water_pct` kept for reference, not a model input) | ESA WorldCover 10 m v200, 2021 (CC BY 4.0) |
| Vegetation / water | `ndvi`, `ndwi`, `ndwi_gao` | Copernicus Sentinel-2 L2A, dry-season (May–Oct) 2023 median, clouds removed with the scene classification layer |
| Soil | `clay_pct`, `sand_pct`, `silt_pct`, `soil_organic_carbon_gkg` (0–30 cm), `soil_wrb_class` | SoilGrids 2.0, 250 m (ISRIC, CC BY 4.0) |
| People | `population_density_per_km2` | WorldPop Global2 R2025A, constrained 100 m, Sri Lanka 2024 (CC BY 4.0) |
| Access | `distance_to_road_m`, `distance_to_major_road_m`, `road_density_km_per_km2`, `distance_to_hospital_m`, `distance_to_river_m` | OpenStreetMap contributors via Overpass API (ODbL), downloaded Nov 2026 |
| Location | `district`, `gn_id`, `adm4_name` (GN), `adm3_name` (DS), `latitude`, `longitude` | Survey Department of Sri Lanka boundaries via HDX COD-AB (CC BY-IGO) |

## Files

| File | Contents | In git |
|---|---|---|
| `eastern_sl_real_training.csv` | Class-stratified sample used to train the models | yes |
| `eastern_sl_real_cells.parquet` | Every 100 m place (~950 k rows) | no (rebuild with s07) |
| `eastern_sl_real_gn.csv` | GN-division summary for the map | yes |
| `gfm_gn_flood_events.csv` | Flooded km² per GN division per date | yes |
| `gfm_scene_log.csv` | Every Sentinel-1 scene used, with observed and flooded km² | yes |
| `dataset_summary.json` | Row and class counts, Medium/High cut-off | yes |

## Known limits (state these in the viva)

1. **Satellite revisit:** Sentinel-1 passes every 6–12 days, so a flood that drains between passes is missed. `flood_days` is a lower bound.
2. **Radar blind spots:** GFM's exclusion mask removes places where Sentinel-1 cannot reliably see flooding: no-sensitivity areas (dense vegetation, urban), water look-alikes (sand, flat impervious ground), topographic distortion with low flood probability, radar shadow and low coverage. In this region that is most of the forested and hilly land, so after the 30-observation rule the dataset covers the lowlands where floods can be observed (see `dataset_summary.json` for the cell count). Towns may look drier than they are.
3. **Surface model:** the Copernicus DEM includes trees and buildings, which raises heights slightly in forest and towns.
4. **Severity means frequency:** how often a place floods, not water depth or damage. No open depth or damage records exist for the region.
5. **OpenStreetMap completeness:** rural roads and clinics may be missing from OSM.
