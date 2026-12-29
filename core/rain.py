"""Rain falling on the East right now, measured by weather satellites.

NOAA's Enterprise Rain Rate joins the weather satellites around the world (Himawari over Sri Lanka) into
one picture every 10 minutes, 2 km a pixel. It is public, needs no login and arrives about 15 to 20 minutes
after it was taken. Only the small part over the East is read, and kept as one small file per picture in data/live/rain.

Used by the running site (backend/forecast.py) and by the AI forecast (scripts/live_forecast.py).
"""
from __future__ import annotations

import re
import warnings
from concurrent.futures import ProcessPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from core.hybrid import LIVE

BUCKET = "https://noaa-enterprise-rainrate-pds.s3.amazonaws.com/"
FOLDER = LIVE / "rain"
NORTH, WEST, PIXEL, SHAPE = 9.0, 80.6, 0.02, (131, 71)  # the part of the world picture that covers the East
KEEP_DAYS = 8
SRI_LANKA = timedelta(hours=5, minutes=30)


def listed(hour: datetime) -> dict[str, str]:
    """Every picture of one UTC hour: its time (YYYYmmddHHMM) and file. The one joined from most satellites counts."""
    reply = httpx.get(BUCKET, params={"list-type": "2", "prefix": f"BLEND/RainRate-Blend-INST/{hour:%Y/%m/%d/%H}/"}, timeout=30)
    reply.raise_for_status()
    found = re.findall(r"<Key>([^<]+GLB-(\d)[^<]+_s(\d{12})[^<]+)</Key>", reply.text)
    return {taken: key for key, satellites, taken in sorted(found, key=lambda f: f[1])}


def fetch(taken: str, key: str) -> bool:
    """Read the East out of one world picture and save it, in tenths of a mm an hour (below 0 = not seen).

    False when the picture does not show the East: the first version of a picture often comes without Himawari.
    """
    import rasterio
    from rasterio.windows import Window

    window = Window(round((WEST + 180) / PIXEL), round((70 - NORTH) / PIXEL), SHAPE[1], SHAPE[0])
    settings = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_CHUNK_SIZE="65536", GDAL_HTTP_CONNECTTIMEOUT="10",
                    GDAL_HTTP_TIMEOUT="30")
    with warnings.catch_warnings(), rasterio.Env(**settings):
        warnings.simplefilter("ignore")  # the file carries no map position; its rows and columns are counted instead
        with rasterio.open(f'HDF5:"/vsicurl/{BUCKET}{key}"://RRQPE') as picture:
            east = picture.read(1, window=window)
    if (east < 0).mean() > 0.5:
        return False
    FOLDER.mkdir(parents=True, exist_ok=True)
    part = FOLDER / f"{taken}.part"
    with part.open("wb") as file:
        np.save(file, east)
    part.replace(FOLDER / f"{taken}.npy")  # nobody ever reads a half-written picture
    return True


def saved() -> list[str]:
    """The pictures we have, oldest first, by the time they were taken (UTC)."""
    return sorted(p.stem for p in FOLDER.glob("*.npy"))


def local_time(taken: str) -> datetime:
    return datetime.strptime(taken, "%Y%m%d%H%M") + SRI_LANKA


def newest() -> bool:
    """Fetch the latest picture that shows the East, unless we have it. True when a new one came in."""
    now, have = datetime.now(timezone.utc), saved()
    pictures = {**listed(now - timedelta(hours=1)), **listed(now)}
    new = [taken for taken in sorted(pictures, reverse=True) if not have or taken > have[-1]]
    return any(fetch(taken, pictures[taken]) for taken in new)


def _fetch_hour(hour: datetime) -> None:
    pictures = listed(hour)
    if pictures:
        first = min(pictures)
        fetch(first, pictures[first])


def catch_up(seconds: float = 60) -> None:
    """One picture for every hour of the last days that we missed, newest first, and the old ones deleted.

    Stops after `seconds`: the AI then uses the weather model for the hours still missing, and the next run goes on.
    """
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    have = {taken[:10] for taken in saved()}
    missing = [h for n in range(1, KEEP_DAYS * 24) if f"{(h := now - timedelta(hours=n)):%Y%m%d%H}" not in have]
    if missing:
        pool = ProcessPoolExecutor(6)  # the picture library reads one file at a time per process
        wait([pool.submit(_fetch_hour, hour) for hour in missing], timeout=seconds)
        pool.shutdown(cancel_futures=True)
    for taken in saved():
        if taken < f"{now - timedelta(days=KEEP_DAYS + 1):%Y%m%d%H%M}":
            (FOLDER / f"{taken}.npy").unlink()


def rates(places: pd.DataFrame, since: datetime | None = None) -> pd.DataFrame:
    """mm an hour in every saved picture (rows, Sri Lanka time) at every place (columns); empty where not seen."""
    row = ((NORTH - places["latitude"]) / PIXEL).round().astype(int).to_numpy()
    column = ((places["longitude"] - WEST) / PIXEL).round().astype(int).to_numpy()
    pictures = [taken for taken in saved() if since is None or local_time(taken) >= since]
    values = np.array([np.load(FOLDER / f"{taken}.npy")[row, column] for taken in pictures], dtype=float).reshape(-1, len(places))
    table = pd.DataFrame(values / 10, index=pd.DatetimeIndex([local_time(t) for t in pictures]), columns=places.index)
    return table.where(table >= 0)


def hourly(places: pd.DataFrame, since: datetime | None = None) -> pd.DataFrame:
    """mm in every hour the satellites saw (rows, start of the hour), averaged over the villages of each town."""
    by_town = rates(places, since).T.groupby(places["town"]).mean().T
    return by_town.groupby(by_town.index.floor("h")).mean()
