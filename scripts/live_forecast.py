"""Live flood forecast for every village the radar can judge: today and the next three days.

The site runs this by itself when it starts, every 3 hours, and more often when it rains (backend/forecast.py).
By hand:  .venv\\Scripts\\python.exe scripts\\live_forecast.py

1. adds satellite pictures published since the last run (scripts/satellite_update.py)
2. downloads the last 30 days of rain and river flow, and the rain forecast (Open-Meteo), and joins them with
   the rain the weather satellites measured up to this hour (core/rain.py)
3. asks the hybrid (LightGBM + two-branch deep network) for each village's chance of flooding and level
4. saves data/live/forecast_<today>.json, and checks earlier forecasts against
   satellite pictures taken after they were issued
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import joblib
import lightgbm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from core import hybrid, rain, real_data  # noqa: E402
from core.hybrid import CLASSES, LIVE, LOOKBACK, MANAMPITIYA, MODEL_DIR, STATUSES  # noqa: E402
from fetch_daily_hydrology import DISCHARGE_CSV, _get_json, glofas_daily, towns  # noqa: E402

DAYS_AHEAD = 3
SCALE_LIMITS = 0.5, 2
FORECAST_API = "https://api.open-meteo.com/v1/forecast?"


def join_measured(model: pd.DataFrame, seen: pd.DataFrame) -> pd.DataFrame:
    """Hourly rain per town: where the satellites measured, the average of what they saw and what the model says.

    The AI learned from the model's rain, so the satellites' amounts are first put on the model's scale. Tested on two
    flood seasons (scripts/check_measured_rain.py): fewer false alarms one day ahead, no real difference further ahead.
    """
    seen = seen.reindex(index=model.index, columns=model.columns)
    both = seen.notna() & model.notna()
    scale = np.clip(model[both].sum().sum() / max(seen[both].sum().sum(), 1), *SCALE_LIMITS)
    return model.where(~both, (model + seen * scale) / 2)


def weather(issue: date) -> dict[str, pd.DataFrame]:
    """Per town: rain, local river and Mahaweli flow from 30 days ago to 3 days ahead."""
    start, end = issue - timedelta(days=LOOKBACK), issue + timedelta(days=DAYS_AHEAD)
    river = pd.read_csv(DISCHARGE_CSV).drop_duplicates("site").set_index("site")[["grid_latitude", "grid_longitude"]]
    flow = lambda lat, lon: glofas_daily(lat, lon, start, issue).set_index("date")["discharge_m3s"]
    hours = {t["site"]: _get_json(FORECAST_API + urlencode({
        "latitude": t["latitude"], "longitude": t["longitude"], "start_date": start, "end_date": end,
        "hourly": "precipitation", "timezone": "Asia/Colombo"}), attempts=2)["hourly"] for t in towns()}
    model = pd.DataFrame({site: pd.Series(h["precipitation"], pd.to_datetime(h["time"]), dtype=float) for site, h in hours.items()})
    fallen = join_measured(model, rain.hourly(pd.read_csv(MODEL_DIR / "village_factors.csv", index_col="gn_id")))
    daily = fallen.groupby(fallen.index.date).sum(min_count=24)
    upstream = flow(*MANAMPITIYA)
    out = {}
    for site in daily:
        frame = pd.DataFrame({"rain": daily[site], "flow": flow(*river.loc[site]), "upstream": upstream})
        # river flow stays at yesterday's value, as in the test: past river forecasts are not archived
        frame.loc[issue:, ["flow", "upstream"]] = frame.loc[issue - timedelta(days=1), ["flow", "upstream"]].to_numpy()
        if len(frame) != LOOKBACK + DAYS_AHEAD + 1 or frame.isna().any(axis=None):
            raise RuntimeError(f"Open-Meteo returned incomplete weather for {site}")
        out[site] = frame
    return out


def predict(issue: date, conditions: dict[str, pd.DataFrame], obs: pd.DataFrame) -> pd.DataFrame:
    """One row per village and day: the chance of flooding, what the site says about it (STATUSES) and the level (CLASSES)."""
    import tensorflow as tf

    network = tf.keras.models.load_model(MODEL_DIR / "two_branch.keras")
    trees = lightgbm.Booster(model_file=MODEL_DIR / "lightgbm.txt")
    bundle = joblib.load(MODEL_DIR / "scaling.joblib")
    villages = pd.read_csv(MODEL_DIR / "village_factors.csv", index_col="gn_id")
    rows = pd.concat([pd.DataFrame({"gn_id": villages.index, "lead": lead}) for lead in range(DAYS_AHEAD + 1)],
                     ignore_index=True)
    rows["date"] = pd.Timestamp(issue) + pd.to_timedelta(rows["lead"], unit="D")
    rows["cut"] = pd.Timestamp(issue) + pd.Timedelta(days=1)  # every picture we have, today's included
    known = hybrid.known_before(rows, obs, villages)
    place = hybrid.place_table(rows, villages.drop(columns=hybrid.PLACE_COLUMNS), known)
    raw = np.stack([conditions[town].iloc[lead:lead + LOOKBACK].to_numpy()
                    for town, lead in zip(rows["gn_id"].map(villages["town"]), rows["lead"])])
    p = hybrid.predict(network, trees, raw, hybrid.scale_facts(place, raw, bundle), bundle)
    chance = 1 - p[:, 0]
    return rows.assign(chance=chance, status=np.digitize(chance, [hybrid.WARN, hybrid.EXPECTED]), level=hybrid.levels(p),
                       town=rows["gn_id"].map(villages["town"]))


def check_past(obs: pd.DataFrame) -> list[dict]:
    """Every earlier forecast against satellite pictures taken 1-3 days after it was issued."""
    out = []
    for path in sorted(LIVE.glob("forecast_*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for ahead, day in enumerate(saved["days"]):
            truth = obs[obs["date"] == day].set_index("gn_id")["severity"] > 0
            said = pd.Series({v["gn_id"]: v["days"][ahead]["level"] != "Low" for v in saved["villages"]})
            both = pd.DataFrame({"said": said, "wet": truth}).dropna().astype(bool)
            if ahead and len(both):
                out.append({"issued": saved["days"][0], "day": day, "days_ahead": ahead, "villages": len(both),
                            "flooded": int(both["wet"].sum()), "found": int((both["said"] & both["wet"]).sum()),
                            "false_alarms": int((both["said"] & ~both["wet"]).sum())})
    return out


def main() -> None:
    issue = date.today()
    try:
        import satellite_update
        satellite_update.update()
    except Exception as exc:  # noqa: BLE001 - the forecast still works from the pictures already saved
        print(f"no satellite update this time: {exc}", flush=True)
    try:
        rain.catch_up()
    except Exception as exc:  # noqa: BLE001 - the forecast still works with the weather model's rain alone
        print(f"no rain pictures this time: {exc}", flush=True)
    obs = hybrid.observations()
    conditions = weather(issue)
    rows = predict(issue, conditions, obs)

    pictures = rain.saved()
    names = real_data.profiles().set_index("gn_id")[["name", "ds_division", "district"]]
    last, seen = obs.groupby("gn_id").last(), (obs["severity"] > 0).groupby(obs["gn_id"]).agg(["sum", "size"])
    villages = [{
        "gn_id": int(gn_id), **names.loc[gn_id].to_dict(), "town": g["town"].iloc[0],
        "last_picture": str(last.loc[gn_id, "date"].date()), "last_flooded_share": round(float(last.loc[gn_id, "share"]), 3),
        "flooded_pictures": int(seen.loc[gn_id, "sum"]), "pictures": int(seen.loc[gn_id, "size"]),
        "days": [{"status": STATUSES[r.status], "level": CLASSES[r.level], "chance": round(float(r.chance), 3)}
                 for r in g.itertuples()],
    } for gn_id, g in rows.groupby("gn_id")]
    days = [str(issue + timedelta(days=n)) for n in range(DAYS_AHEAD + 1)]
    out = {
        "issued_at": datetime.now().astimezone().isoformat(timespec="minutes"),
        "days": days,
        "latest_satellite_picture": str(obs["date"].max().date()),
        "counts": [{"day": d, **{s: sum(v["days"][n]["status"] == s for v in villages) for s in STATUSES[1:]}}
                   for n, d in enumerate(days)],
        "weather": {site: [{"day": str(day), "mm": round(r.rain, 1), "river": round(r.flow, 1), "mahaweli": round(r.upstream, 1)}
                           for day, r in frame.iterrows()] for site, frame in conditions.items()},
        "rain_measured_until": rain.local_time(pictures[-1]).isoformat(timespec="minutes") if pictures else None,
        "villages": villages,
        "past_forecasts": check_past(obs),
    }
    LIVE.mkdir(parents=True, exist_ok=True)
    part = LIVE / "forecast.part"
    part.write_text(json.dumps(out), encoding="utf-8")
    part.replace(LIVE / f"forecast_{issue}.json")  # the site never sees a half-written file
    print(f"forecast for {len(villages)} villages saved:", out["counts"], flush=True)


if __name__ == "__main__":
    main()
