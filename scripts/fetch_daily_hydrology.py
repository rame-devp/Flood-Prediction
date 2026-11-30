"""Fetch real daily rainfall and modelled river discharge for the six Eastern towns.

Outputs (both real, non-synthetic sources):

* data/daily/chirps_daily_rainfall.csv
    CHIRPS v2.0 daily rainfall (mm/day), area average of a ~0.06 degree box
    around each town, from NASA SERVIR ClimateSERV
    (https://climateserv.servirglobal.net). If ClimateSERV cannot be reached
    for a town, the Open-Meteo historical archive (ERA5 reanalysis) is used
    instead and the ``source`` column says so.

* data/daily/glofas_daily_discharge.csv
    GloFAS river discharge (m3/s) at the river cell nearest each town, from
    the Open-Meteo Flood API (https://open-meteo.com/en/docs/flood-api).
    This is a MODELLED reanalysis, not a gauge reading. The proposal allows
    discharge "where available"; it is used as a stand-in because no
    Irrigation Department gauge records are available to the team.

Usage:
    .venv\\Scripts\\python.exe scripts\\fetch_daily_hydrology.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import risk_index

OUTPUT_DIR = PROJECT_ROOT / "data" / "daily"
RAIN_CSV = OUTPUT_DIR / "chirps_daily_rainfall.csv"
DISCHARGE_CSV = OUTPUT_DIR / "glofas_daily_discharge.csv"

START = date(2015, 1, 1)
CLIMATESERV = "https://climateserv.servirglobal.net/api/"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FLOOD = "https://flood-api.open-meteo.com/v1/flood"
BOX_HALF_WIDTH_DEG = 0.03
CACHE_DIR = OUTPUT_DIR / "_cache"  # one file per town/year so retries resume


def _get_json(url: str, timeout: int = 120, attempts: int = 8):
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - retry any network failure
            last_error = exc
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"Request failed after {attempts} attempts: {url[:120]}") from last_error


def towns() -> list[dict]:
    config = risk_index.load_config()["towns"]
    return [
        {"site": name, "latitude": float(c["latitude"]), "longitude": float(c["longitude"])}
        for name, c in config.items()
    ]


def climateserv_chirps_daily(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    d = BOX_HALF_WIDTH_DEG
    polygon = {
        "type": "Polygon",
        "coordinates": [[[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d],
                         [lon - d, lat + d], [lon - d, lat - d]]],
    }
    query = urllib.parse.urlencode({
        "datatype": 0,  # CHIRPS
        "begintime": start.strftime("%m/%d/%Y"),
        "endtime": end.strftime("%m/%d/%Y"),
        "intervaltype": 0,  # daily
        "operationtype": 5,  # average over the polygon
        "geometry": json.dumps(polygon),
        "isZip_CurrentDataType": "false",
    })
    request_id = _get_json(CLIMATESERV + "submitDataRequest/?" + query)[0]
    for _ in range(120):
        progress = _get_json(CLIMATESERV + "getDataRequestProgress/?id=" + request_id)
        if float(progress[0]) >= 100:
            break
        if float(progress[0]) < 0:
            raise RuntimeError("ClimateSERV reported a failed request")
        time.sleep(2)
    payload = _get_json(CLIMATESERV + "getDataFromRequest/?id=" + request_id)
    rows = [
        {"date": pd.to_datetime(item["date"], format="%m/%d/%Y").date(),
         "rainfall_mm": float(item["value"]["avg"])}
        for item in payload.get("data", [])
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # ClimateSERV marks missing days with large negative values.
    return frame[frame["rainfall_mm"] >= 0]


def open_meteo_era5_daily(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "precipitation_sum", "timezone": "Asia/Colombo",
    })
    payload = _get_json(OPEN_METEO_ARCHIVE + "?" + query)
    daily = payload["daily"]
    frame = pd.DataFrame({"date": pd.to_datetime(daily["time"]).date,
                          "rainfall_mm": daily["precipitation_sum"]})
    return frame.dropna()


def glofas_daily(lat: float, lon: float, start: date, end: date) -> pd.DataFrame:
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "river_discharge",
    })
    payload = _get_json(OPEN_METEO_FLOOD + "?" + query)
    daily = payload["daily"]
    frame = pd.DataFrame({"date": pd.to_datetime(daily["time"]).date,
                          "discharge_m3s": daily["river_discharge"]})
    frame.attrs["grid_latitude"] = payload.get("latitude")
    frame.attrs["grid_longitude"] = payload.get("longitude")
    return frame.dropna()


def fetch_rainfall(sites: list[dict], end: date) -> pd.DataFrame:
    frames = []
    for site in sites:
        parts = []
        source = "CHIRPS v2.0 daily (NASA SERVIR ClimateSERV, area average)"
        try:
            # One request per year keeps each ClimateSERV job small.
            for year in range(START.year, end.year + 1):
                chunk_start = max(START, date(year, 1, 1))
                chunk_end = min(end, date(year, 12, 31))
                cache = CACHE_DIR / f"chirps_{site['site'].replace(' ', '_')}_{year}.csv"
                # Past years never change, so reuse them; always refresh the current year.
                if cache.is_file() and year < end.year:
                    parts.append(pd.read_csv(cache, parse_dates=["date"]).assign(date=lambda f: f["date"].dt.date))
                    continue
                chunk = climateserv_chirps_daily(site["latitude"], site["longitude"], chunk_start, chunk_end)
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                chunk.to_csv(cache, index=False)
                parts.append(chunk)
                print(f"  {site['site']}: CHIRPS daily {year} ok", flush=True)
            frame = pd.concat(parts, ignore_index=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {site['site']}: ClimateSERV failed ({exc}); using Open-Meteo ERA5", flush=True)
            frame = open_meteo_era5_daily(site["latitude"], site["longitude"], START, end)
            source = "ERA5 reanalysis daily precipitation (Open-Meteo archive) - fallback"
        frame = frame.drop_duplicates("date").sort_values("date")
        frame.insert(0, "site", site["site"])
        frame["latitude"] = site["latitude"]
        frame["longitude"] = site["longitude"]
        frame["source"] = source
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


RIVER_SEARCH_RADIUS_DEG = 0.15  # ~16 km
RIVER_SEARCH_STEP_DEG = 0.05    # GloFAS grid spacing


def nearest_river_cell(lat: float, lon: float) -> tuple[float, float, float]:
    """Find the GloFAS cell near a town with the largest mean discharge.

    Coastal towns often sit on a cell with no river (all values missing), so
    the grid within RIVER_SEARCH_RADIUS_DEG is scanned for one year and the
    cell carrying the main nearby river is used. Returns (lat, lon, km away).
    """
    steps = np.arange(-RIVER_SEARCH_RADIUS_DEG, RIVER_SEARCH_RADIUS_DEG + 1e-9, RIVER_SEARCH_STEP_DEG)
    points = [(round(lat + dy, 4), round(lon + dx, 4)) for dy in steps for dx in steps]
    query = urllib.parse.urlencode({
        "latitude": ",".join(str(p[0]) for p in points),
        "longitude": ",".join(str(p[1]) for p in points),
        "start_date": "2023-01-01", "end_date": "2023-12-31", "daily": "river_discharge",
    })
    payload = _get_json(OPEN_METEO_FLOOD + "?" + query)
    best = None
    for cell in payload if isinstance(payload, list) else [payload]:
        values = pd.Series(cell["daily"]["river_discharge"], dtype=float)
        if values.notna().mean() < 0.9:
            continue
        mean = float(values.mean())
        if best is None or mean > best[2]:
            best = (float(cell["latitude"]), float(cell["longitude"]), mean)
    if best is None:
        raise RuntimeError(f"No GloFAS river cell within {RIVER_SEARCH_RADIUS_DEG} deg of {lat}, {lon}")
    km = float(np.hypot((best[0] - lat) * 111.0, (best[1] - lon) * 111.0 * np.cos(np.radians(lat))))
    return best[0], best[1], km


def fetch_discharge(sites: list[dict], end: date) -> pd.DataFrame:
    frames = []
    for site in sites:
        frame = glofas_daily(site["latitude"], site["longitude"], START, end)
        distance_km = 0.0
        if len(frame) < 0.9 * (end - START).days:
            cell_lat, cell_lon, distance_km = nearest_river_cell(site["latitude"], site["longitude"])
            frame = glofas_daily(cell_lat, cell_lon, START, end)
            print(f"  {site['site']}: no river at town point; using river cell {cell_lat}, {cell_lon} "
                  f"({distance_km:.1f} km away)", flush=True)
        frame.insert(0, "site", site["site"])
        frame["grid_latitude"] = frame.attrs.get("grid_latitude")
        frame["grid_longitude"] = frame.attrs.get("grid_longitude")
        frame["distance_from_town_km"] = round(distance_km, 2)
        frame["source"] = "GloFAS river discharge reanalysis (Open-Meteo Flood API) - MODELLED, not gauge"
        frames.append(frame)
        print(f"  {site['site']}: GloFAS discharge ok ({len(frame)} days)", flush=True)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    end = date.today() - timedelta(days=1)
    sites = towns()
    print("Fetching daily rainfall...", flush=True)
    rain = fetch_rainfall(sites, end)
    rain.to_csv(RAIN_CSV, index=False)
    print(f"Saved {len(rain):,} rows to {RAIN_CSV} "
          f"({rain['date'].min()} to {rain['date'].max()})", flush=True)
    print("Fetching GloFAS discharge...", flush=True)
    discharge = fetch_discharge(sites, end)
    discharge.to_csv(DISCHARGE_CSV, index=False)
    print(f"Saved {len(discharge):,} rows to {DISCHARGE_CSV}", flush=True)


if __name__ == "__main__":
    main()
