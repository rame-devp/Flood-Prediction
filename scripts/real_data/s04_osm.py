"""Step 4: roads, health facilities and rivers from OpenStreetMap.

Source: OpenStreetMap contributors (ODbL), queried through the Overpass API.
Layers: distance_to_road_m, distance_to_major_road_m, road_density_km_per_km2,
        distance_to_hospital_m, distance_to_river_m (mapped rivers, streams, canals)
"""
from __future__ import annotations

import json
import time

import numpy as np
import requests
from pyproj import Transformer
from rasterio import features
from scipy import ndimage
from shapely.geometry import LineString, Point, mapping

from common import CRS, RAW, load_grid, write_layer

# Public Overpass servers go down for hours at a time, so rotate through several mirrors
OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
BBOX = "6.45,80.70,9.05,81.95"   # south, west, north, east (degrees)
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link", "secondary_link"}
ROADS = MAJOR | {"tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service", "track"}
QUERIES = {
    "roads": f'[out:json][timeout:600];way["highway"~"^({"|".join(sorted(ROADS))})$"]({BBOX});out geom;',
    "health": (f'[out:json][timeout:300];(node["amenity"~"^(hospital|clinic|doctors)$"]({BBOX});'
               f'way["amenity"~"^(hospital|clinic)$"]({BBOX});node["healthcare"="hospital"]({BBOX}););out center;'),
    "waterways": f'[out:json][timeout:600];way["waterway"~"^(river|stream|canal)$"]({BBOX});out geom;',
}


def overpass(name: str) -> dict:
    cache = RAW / "osm" / f"{name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(12):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": QUERIES[name]}, timeout=900,
                              headers={"User-Agent": "FloodGuard-research/1.0"})
            r.raise_for_status()
            data = r.json()
            data["_fetched"] = time.strftime("%Y-%m-%d")
            data["_endpoint"] = url
            cache.write_text(json.dumps(data), encoding="utf-8")
            return data
        except Exception as exc:
            print(f"  overpass {name} attempt {attempt + 1} failed: {str(exc)[:100]}", flush=True)
            time.sleep(30)
    raise RuntimeError(f"Overpass failed for {name}")


def lines(data, keep=lambda tags: True):
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    out = []
    for el in data["elements"]:
        if el.get("type") != "way" or "geometry" not in el or not keep(el.get("tags", {})):
            continue
        xs, ys = to_utm.transform([p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]])
        if len(xs) >= 2:
            out.append(LineString(zip(xs, ys)))
    return out


def points(data):
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    pts = []
    for el in data["elements"]:
        lat = el.get("lat") or el.get("center", {}).get("lat")
        lon = el.get("lon") or el.get("center", {}).get("lon")
        if lat is not None:
            pts.append(Point(*to_utm.transform(lon, lat)))
    return pts


def distance(geoms, grid):
    mask = features.rasterize(((mapping(g), 1) for g in geoms), out_shape=(grid["height"], grid["width"]),
                              transform=grid["transform"], fill=0, dtype="uint8", all_touched=True)
    return ndimage.distance_transform_edt(mask == 0) * grid["res"], mask


def main():
    grid = load_grid()
    roads = overpass("roads")
    road_lines = lines(roads)
    major_lines = lines(roads, keep=lambda t: t.get("highway") in MAJOR)
    d_road, road_mask = distance(road_lines, grid)
    d_major, _ = distance(major_lines, grid)
    write_layer("distance_to_road_m", d_road, grid, nodata=np.nan, description="OSM: distance to any road/track")
    write_layer("distance_to_major_road_m", d_major, grid, nodata=np.nan,
                description="OSM: distance to motorway/trunk/primary/secondary road")
    # road density: km of road per km2 within a 1 km window
    seg = features.rasterize(((mapping(g), 1) for g in road_lines), out_shape=(grid["height"], grid["width"]),
                             transform=grid["transform"], fill=0, dtype="uint8")
    dens = ndimage.uniform_filter(seg.astype("float32"), size=11) * (grid["res"] / 1000) / (grid["res"] / 1000) ** 2
    write_layer("road_density_km_per_km2", dens, grid, nodata=np.nan, description="OSM road length per km2 (1.1 km window)")

    health = points(overpass("health"))
    d_h, _ = distance([p.buffer(1) for p in health], grid)
    write_layer("distance_to_hospital_m", d_h, grid, nodata=np.nan,
                description="OSM: distance to hospital/clinic/doctors")

    ww = overpass("waterways")
    rivers = lines(ww)
    d_r, _ = distance(rivers, grid)
    write_layer("distance_to_river_m", d_r, grid, nodata=np.nan, description="OSM: distance to mapped river/stream/canal")
    print(f"roads: {len(road_lines):,} (major {len(major_lines):,}); health facilities: {len(health)}; "
          f"waterways: {len(rivers):,}; fetched {roads.get('_fetched')}")


if __name__ == "__main__":
    main()
