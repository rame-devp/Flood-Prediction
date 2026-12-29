"""Keeps the site live for as long as it runs: the rain, the village forecast and the alerts.

start() begins two loops. One reads the newest satellite rain picture, every 10 minutes as they come out.
The other makes the forecast with scripts/live_forecast.py, a separate program so the website never waits
for it: at once, every 3 hours, every 30 minutes while it rains, and immediately when rain starts in a
district. After each forecast backend/alerts.py tells people what is new. Without internet the last saved
forecast stays on the site, with the time it was made, and it tries again in 5 minutes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import pandas as pd

from backend import alerts
from core import rain, real_data
from core.data import PROJECT_ROOT
from core.hybrid import LIVE, MODEL_DIR

SCRIPT = PROJECT_ROOT / "scripts" / "live_forecast.py"
MEASURED = PROJECT_ROOT / "experiments" / "measured_rain" / "results.json"  # from scripts/check_measured_rain.py
REFRESH, RAINING, RETRY = 3 * 3600, 30 * 60, 5 * 60  # seconds between forecasts: normally, in rain, after a failure
STUCK = 15 * 60  # a forecast takes one to two minutes; one that hangs must not end the live system
WET, AREA, DRY = 1.0, 0.05, timedelta(hours=6)  # rain in a district: 1 mm an hour on 5% of its villages; new after 6 dry hours
OLD = timedelta(hours=1)  # an older rain picture says nothing about now
LAND = ["elevation_m", "distance_to_river_m", "population_density_per_km2", "built_up_pct", "hand_m",
        "distance_to_drainage_m", "twi", "ndvi", "ndwi", "road_density_km_per_km2", "distance_to_road_m"]
SOILS = (  # SoilGrids 2.0 gives the soil type as a number from 0 to 29, in this order (ISRIC data hub)
    "Acrisols Albeluvisols Alisols Andosols Arenosols Calcisols Cambisols Chernozems Cryosols Durisols Ferralsols "
    "Fluvisols Gleysols Gypsisols Histosols Kastanozems Leptosols Lixisols Luvisols Nitisols Phaeozems Planosols "
    "Plinthosols Podzols Regosols Solonchaks Solonetz Stagnosols Umbrisols Vertisols").split()
status = {"updating": False, "problem": None}
rain_started: set[str] = set()  # districts where rain began since the last forecast


def run_once() -> bool:
    status["updating"] = True
    try:
        run = subprocess.run([sys.executable, str(SCRIPT)], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, errors="replace", timeout=STUCK)
        ok, said = run.returncode == 0, run.stderr if run.returncode else run.stdout
    except subprocess.TimeoutExpired:
        ok, said = False, "stopped, because it had been stuck for too long"
    print("Live forecast:", (said.strip().splitlines() or ["ended without a word"])[-1], flush=True)
    status.update(updating=False, problem=None if ok else "The last update failed. Trying again in 5 minutes.")
    return ok


def just_started(raining: pd.DataFrame) -> list[str]:
    """Districts (columns) where rain began in the last picture (rows), after 6 dry hours."""
    last = raining.index[-1]
    before = raining[(raining.index < last) & (raining.index >= last - DRY)]
    return [d for d in raining if len(before) and raining[d].iloc[-1] and not before[d].any()]


@lru_cache(maxsize=1)
def _villages() -> pd.DataFrame:
    """The places with an AI forecast, with their town and the land factors exactly as the AI reads them."""
    return pd.read_csv(MODEL_DIR / "village_factors.csv", index_col="gn_id")


@lru_cache(maxsize=1)
def _sky(pictures: tuple[str, ...]) -> dict:
    """Everything the site says about the rain, worked out once per new picture."""
    places, taken = real_data.profiles().set_index("gn_id"), rain.local_time(pictures[-1])
    rates = rain.rates(places, since=taken - DRY)
    raining, last = (rates >= WET).T.groupby(places["district"]).mean().T >= AREA, rates.iloc[-1].fillna(0)
    now = rain.rates(_villages(), since=taken).iloc[-1].groupby(_villages()["town"]).mean().dropna()
    today = rain.hourly(_villages(), since=datetime.combine(taken, datetime.min.time())).sum()
    return {"taken": taken.isoformat(timespec="minutes"), "started": just_started(raining),
            "villages": {int(gn): float(mm) for gn, mm in last[last > 0].items()},
            "towns": {town: {"now": round(float(now[town]), 1), "today": round(float(today[town]), 1)} for town in now.index},
            "districts": [{"name": name, "raining": bool(raining[name].iloc[-1]), "villages": len(here),
                           "villages_with_rain": int((here >= WET).sum()), "heaviest": float(here.max()),
                           "heaviest_at": real_data.spoken_name(*places.loc[here.idxmax(), ["name", "ds_division"]])}
                          for name, here in last.groupby(places["district"])]}


def rain_now() -> dict | None:
    """What the weather satellites see: rain in every village, town area and district. None without a recent picture."""
    pictures, now = rain.saved(), datetime.now(timezone.utc).replace(tzinfo=None) + rain.SRI_LANKA
    if not pictures or now - rain.local_time(pictures[-1]) > OLD:
        return None
    return _sky(tuple(pictures))


def _watch_rain() -> None:
    while True:
        try:
            if rain.newest() and (now := rain_now()):
                rain_started.update(now["started"])
        except Exception as exc:  # noqa: BLE001 - no internet for a while must not end the watch
            print("No new rain picture:", exc, flush=True)
        time.sleep(120)


def pause() -> int:
    """Seconds to wait after the last forecast before making the next one."""
    if status["problem"]:
        return RETRY
    if rain_started:
        return 0
    now = rain_now()
    return RAINING if now and any(d["raining"] for d in now["districts"]) else REFRESH


def _keep_fresh() -> None:
    ended = 0.0  # so the first forecast is made at once
    while True:
        try:
            if time.time() >= ended + pause():  # clock time, so a laptop that was asleep catches up
                started = sorted(rain_started)
                ok, ended = run_once(), time.time()
                if ok:
                    rain_started.difference_update(started)
                    alerts.check(latest(), started)
        except Exception as exc:  # noqa: BLE001 - whatever goes wrong once, the site must go on forecasting
            print("Live loop:", repr(exc), flush=True)
        time.sleep(20)


def start() -> None:
    for loop in (_watch_rain, _keep_fresh):
        threading.Thread(target=loop, daemon=True).start()


def latest() -> dict | None:
    """The newest saved forecast, or None before the first one is ready."""
    saved = sorted(LIVE.glob("forecast_*.json"))
    found = json.loads(saved[-1].read_text(encoding="utf-8")) if saved else None
    # files made before 29 December 2026 lack parts the site needs; the oldest would even read as "no flooding"
    return found if found and "weather" in found else None


def land_factors(gn_id: int) -> dict | None:
    """What the AI knows about the land of one village (its rain and past floods are in the forecast)."""
    if gn_id not in _villages().index:
        return None
    row = _villages().loc[gn_id]
    kind = lambda group: next(name.removeprefix(group) for name in row.index if name.startswith(group) and row[name] == 1)
    soil = int(kind("soil_wrb_class_"))
    return {**{name: round(float(row[name]), 3) for name in LAND if pd.notna(row[name])},
            "land_cover": kind("landcover_class_").replace("_", " "), "soil": SOILS[soil] if soil >= 0 else None}


def _metrics() -> dict:
    return json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))


def test_scores() -> dict:
    """How the same model did on 2024 onward, using only what was known 1-3 days ahead."""
    return _metrics()["forecast_test"]


def test_details() -> dict:
    """Everything the methodology page says about the early-warning model."""
    m = _metrics()
    keep = ("flood_pr_auc", "csi_flood", "auc_ovr_macro", "f1_macro")
    return {"rows": m["rows"], "test": m["forecast_test"],
            "models": [{"model": name, "chosen_on": r["chosen_on_2019_2023"]["flood_pr_auc"],
                        **{k: r["test_2024_on"][k] for k in keep}} for name, r in m["results"].items()],
            "importance": [{"input": k, "skill_lost": v} for k, v in m["hybrid_permutation_importance"].items()],
            "measured_rain": json.loads(MEASURED.read_text(encoding="utf-8"))}
