"""Does the rain the satellites measure make the forecast better? Two flood seasons replayed.

For November-December 2025 and for December 2026 the hybrid learns only from the years before. Every forecast, 1 to
3 days ahead, is then made four ways: early in the morning, when today's rain is still a forecast, and late in the
evening, when it has fallen; each with the weather model's rain alone, and with the satellites' rain joined to it by
the live site's own function.

By hand, about 10 minutes:  .venv\\Scripts\\python.exe scripts\\check_measured_rain.py
The result, experiments/measured_rain/results.json, is shown on the site's How it works page.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.update(TF_NUM_INTRAOP_THREADS="3", TF_NUM_INTEROP_THREADS="1")  # both seasons learn at the same time

import train_real_hybrid as training  # noqa: E402
from core import hybrid, rain  # noqa: E402
from live_forecast import join_measured  # noqa: E402

SEASONS = {"November-December 2025": ("2025-11-08", "2025-12-20"), "December 2026": ("2026-12-01", "2026-12-22")}
MEASURED_CSV = training.DAILY / "satellite_daily_rainfall.csv"
OUT = ROOT / "experiments" / "measured_rain" / "results.json"
REDRAWS = 300
DAY = pd.Timedelta(days=1)


def known_rain(rows: pd.DataFrame, lead: int, evening: bool, measured: bool) -> np.ndarray:
    """The 30 days of weather before each village-date, as they stood on the day of issue, `lead` days earlier."""
    raw, town = training.issued_sequences(rows, lead), rows["town"].to_numpy()
    fell = pd.DataFrame({site: days["rainfall_mm"] for site, days in training.daily_weather().items()})
    seen = pd.read_csv(MEASURED_CSV, parse_dates=["date"]).pivot(index="date", columns="site", values="rainfall_mm")
    for date, here in rows.reset_index(drop=True).groupby("date").indices.items():
        issue = date - lead * DAY
        one = pd.Series(here, town[here]).groupby(level=0).first()  # every village of a town has the same weather
        model = pd.DataFrame(raw[one, :, 0].T, pd.date_range(date - training.LOOKBACK * DAY, date - DAY), one.index, float)
        if evening:
            model.loc[issue] = fell.loc[issue]
        if measured:
            model = join_measured(model, seen.loc[issue - (rain.KEEP_DAYS - 1) * DAY:issue if evening else issue - DAY])
        raw[here, :, 0] = model[town[here]].to_numpy().T
    return raw


def replay(season: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """What really happened on every village-date of one season, its date, and the four forecasts at each lead time."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(training.SEED)
    rows, _, static, raw, _, _ = training.examples()
    y, start = rows["severity"].to_numpy(), pd.Timestamp(SEASONS[season][0])
    past, now = np.flatnonzero(rows["date"].dt.year < start.year), np.flatnonzero(rows["date"].between(*SEASONS[season]))
    network, trees, bundle = training.fit_hybrid(static.iloc[past], raw[past], y[past])
    print(f"{season}: learned from {len(past):,} village-dates", flush=True)
    said = {}
    for lead in training.LEADS:
        for when in ("morning", "evening"):
            for measured in (False, True):
                weather = known_rain(rows.iloc[now], lead, when == "evening", measured)
                facts = hybrid.scale_facts(static.iloc[now], weather, bundle)
                said[lead, when, measured] = hybrid.predict(network, trees, weather, facts, bundle)
    return y[now], rows["date"].to_numpy()[now], said


def main() -> None:
    with ProcessPoolExecutor(len(SEASONS)) as pool:
        parts = list(pool.map(replay, SEASONS))
    y, dates = (np.concatenate([part[i] for part in parts]) for i in (0, 1))
    by_date, chance = [np.flatnonzero(dates == d) for d in np.unique(dates)], np.random.default_rng(training.SEED)
    redraws = [np.concatenate([by_date[i] for i in chance.integers(0, len(by_date), len(by_date))]) for _ in range(REDRAWS)]
    skill = lambda p, use=slice(None): training.average_precision_score(y[use] > 0, 1 - p[use, 0])

    results = []
    for lead in training.LEADS:
        for when in ("morning", "evening"):
            alone, joined = (np.concatenate([part[2][lead, when, m] for part in parts]) for m in (False, True))
            results.append({
                "days_ahead": lead, "made": when,
                "model_alone": training.alarms(y, alone) | {"pr_auc": round(skill(alone), 3)},
                "with_satellites": training.alarms(y, joined) | {"pr_auc": round(skill(joined), 3)},
                "better_in": round(float(np.mean([skill(joined, use) > skill(alone, use) for use in redraws])), 2)})
            r = results[-1]
            print(lead, when, *(f"{k}: PR-AUC {r[k]['pr_auc']}, caught {r[k]['found']}, false alarms {r[k]['false_alarms']}, "
                                f"expected {r[k]['expected_flooded']}/{r[k]['expected']};" for k in ("model_alone", "with_satellites")),
                  f"better in {r['better_in']:.0%} of redraws", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seasons": list(SEASONS), "dates": len(by_date), "village_dates": len(y),
                               "flooded": int((y > 0).sum()), "redraws": REDRAWS, "results": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
