"""The hybrid model's inputs and answer, shared by training (scripts/train_real_hybrid.py)
and live use (scripts/live_forecast.py), so the live forecast works exactly as it was tested.

The hybrid is the plain average of deep learning (two-branch networks: a Bi-LSTM for the
weather + dense layers for the place) and machine learning (LightGBM).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from core.data import PROJECT_ROOT
from core.real_data import REAL

MODEL_DIR = PROJECT_ROOT / "experiments" / "real_hybrid"
LIVE = PROJECT_ROOT / "data" / "live"
PASSES_CSV = LIVE / "satellite_passes.csv"  # passes newer than the main record (scripts/satellite_update.py)
RECORD_CSV = REAL / "gfm_gn_observations.csv"

MANAMPITIYA = (7.9108, 81.0850)  # Mahaweli, upstream of the Trincomalee / Batticaloa flood plain
LOOKBACK = 30
CLASSES = ["Low", "Medium", "High"]
CUTS = [0.05, 0.25]  # share of a village's observed land under water: Low < 5 %, High >= 25 %
WARN, EXPECTED = 0.25, 0.5  # chance of flooding from which a village is on alert, and flooding is expected
STATUSES = ["none", "alert", "expected"]
AGE_DAYS = (5, 60)  # age of the last picture; training passes are never closer than 5 days
FRESH_DAYS = 15  # how old a picture of other villages may be and still say something about now
PLACE_COLUMNS = ["ds", "town", "latitude", "longitude"]  # in village_factors.csv, but not inputs of the model
RAIN_DAYS = [1, 2, 3, 5, 7, 10, 14, 21, 30]
WEATHER = [f"rain_{n}_days" for n in RAIN_DAYS] + [
    "wettest_of_7_days", "wettest_of_14_days", "wet_ground", "river", "mahaweli", "river_peak", "mahaweli_peak"]


def observations() -> pd.DataFrame:
    """Every usable satellite look at every GN division, with its flood history so far."""
    counts = {"gn_id": int, "observed_cells": int, "flooded_cells": int}  # named, as a file without rows has no types
    parts = [pd.read_csv(p, usecols=["date", *counts], dtype=counts) for p in (RECORD_CSV, PASSES_CSV) if p.exists()]
    obs = pd.concat(parts).drop_duplicates(["date", "gn_id"], keep="last")
    obs["date"] = obs["date"].astype("datetime64[ns]")
    # leave out villages with too little visible land (dense towns, forest), scenes that only clipped the
    # village, and two dates in 2026 whose scenes came without the usual mask and "saw" far more than normal
    typical = obs.groupby("gn_id")["observed_cells"].transform("median")
    whole = (obs["observed_cells"] / typical).between(0.5, 1.5)
    obs = obs[(typical >= 20) & whole].sort_values(["gn_id", "date"])
    obs["share"] = obs["flooded_cells"] / obs["observed_cells"]
    obs["severity"] = np.digitize(obs["share"], CUTS)
    looks = obs.groupby("gn_id").cumcount() + 1
    obs["flood_rate"] = (obs["severity"] > 0).groupby(obs["gn_id"]).cumsum() / looks
    return obs.reset_index(drop=True)


def _recent(share: np.ndarray, age: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean share of land flooded, and share of villages flooded, over the looks that are still fresh."""
    fresh = age <= FRESH_DAYS  # a village never seen has no age and does not count
    share, count = np.where(fresh, share, 0), np.maximum(fresh.sum(-1), 1)
    return share.sum(-1) / count, (share >= CUTS[0]).sum(-1) / count


def known_before(targets: pd.DataFrame, obs: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    """What the satellite had already shown of the village, its neighbours and the whole region.

    Uses only pictures before each row's `cut` day. targets needs gn_id, date (the day being predicted)
    and cut; places has ds, latitude and longitude for every gn_id.
    """
    looks = obs[["date", "gn_id", "share", "flood_rate"]].sort_values(["gn_id", "date"])
    number = (looks["date"] - pd.Timestamp(0)).dt.days
    earlier = looks.groupby("gn_id")["share"]
    looks = looks.assign(second=earlier.shift(1), third=earlier.shift(2), seen=number,
                         wet=number.where(looks["share"] >= CUTS[0]))
    # one line per picture date, one column per village, holding what was known by the end of that date
    wide = lambda column: looks.pivot(index="date", columns="gn_id", values=column).reindex(columns=places.index)
    share, second, third, flood_rate, seen, wet = (
        wide(c).ffill().to_numpy() for c in ("share", "second", "third", "flood_rate", "seen", "wet"))
    highest = wide("share").fillna(0).rolling("60D").max()
    pictures = highest.index
    by_ds = obs.assign(ds=obs["gn_id"].map(places["ds"])).groupby(["date", "ds"])[["flooded_cells", "observed_cells"]].sum()
    area = (by_ds["flooded_cells"] / by_ds["observed_cells"]).unstack("ds").reindex(pictures).ffill()

    newest = pictures.searchsorted(targets["cut"].astype("datetime64[ns]")) - 1  # -1 = no picture yet
    village = places.index.get_indexer(targets["gn_id"])
    day = (targets["date"] - pd.Timestamp(0)).dt.days.to_numpy()

    def at(table: np.ndarray, column: np.ndarray = village, missing: float = 0) -> np.ndarray:
        return np.nan_to_num(np.where(newest >= 0, table[newest, column], np.nan), nan=missing)

    km = places[["latitude", "longitude"]].to_numpy() * [110.6, 109.6]
    near = cKDTree(km).query(km, k=min(11, len(km)))[1].reshape(len(km), -1)[:, 1:]  # the ten nearest villages
    line, around = newest[:, None], near[village]
    near_share, near_wet = _recent(share[line, around], day[:, None] - np.where(line >= 0, seen[line, around], np.nan))
    pairs, row = np.unique(np.column_stack([newest, day]), axis=0, return_inverse=True)
    region = np.array([_recent(share[n], d - seen[n]) if n >= 0 else (0, 0) for n, d in pairs])[row.ravel()]
    return pd.DataFrame({
        "past_flood_rate": at(flood_rate), "last_share": at(share),
        "last_age_days": (day - at(seen, missing=-np.inf)).clip(*AGE_DAYS),
        "ds_last_share": at(area.to_numpy(), area.columns.get_indexer(targets["gn_id"].map(places["ds"]))),
        "second_last_share": at(second), "mean_of_last_3": (at(share) + at(second) + at(third)) / 3,
        "highest_in_60_days": at(highest.to_numpy()),
        "days_since_flooded": (day - at(wet, missing=-np.inf)).clip(AGE_DAYS[0], 2000),
        "neighbours_share": near_share, "neighbours_flooded": near_wet,
        "region_flooded": region[:, 1], "region_share": region[:, 0]}, index=targets.index)


def place_table(rows: pd.DataFrame, factors: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """One line per village and day: land factors, satellite history and season (unscaled)."""
    angle = rows["date"].dt.dayofyear * 2 * np.pi / 365.25
    table = rows[["gn_id"]].join(factors, on="gn_id").drop(columns="gn_id").join(known)
    return table.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))


def weather_totals(raw: np.ndarray) -> np.ndarray:
    """The 30 days as the numbers named in WEATHER. raw: (rows, 30 days, [rain mm, local river, Mahaweli])."""
    rain = raw[:, ::-1, 0]  # newest day first
    return np.column_stack([rain.cumsum(1)[:, [n - 1 for n in RAIN_DAYS]], rain[:, :7].max(1), rain[:, :14].max(1),
                            rain @ 0.9 ** np.arange(LOOKBACK), raw[:, -1, 1:], raw[:, -7:, 1:].max(1)])


def scale_sequence(raw: np.ndarray, bundle: dict) -> np.ndarray:
    return ((np.log1p(raw) - bundle["sequence_mean"]) / bundle["sequence_std"]).astype("float32")


def scale_facts(table: pd.DataFrame, raw: np.ndarray, bundle: dict) -> np.ndarray:
    """Place table + weather totals, each on the same scale, for the machine-learning models."""
    facts = np.hstack([table[bundle["place_columns"]].fillna(bundle["place_fill"]).to_numpy(), np.log1p(weather_totals(raw))])
    return ((facts - bundle["facts_mean"]) / bundle["facts_std"]).clip(-6, 6).astype("float32")


def predict(network, trees, raw: np.ndarray, facts: np.ndarray, bundle: dict) -> np.ndarray:
    """Chances of Low / Medium / High from the hybrid. facts are already scaled, raw is not."""
    place = facts[:, :len(bundle["place_columns"])]  # the network reads the weather itself, day by day
    deep = network.predict([scale_sequence(raw, bundle), place], batch_size=8192, verbose=0)
    return (deep + trees.predict(facts)) / 2


def levels(p: np.ndarray) -> np.ndarray:
    """0 Low (no warning) while the chance of flooding is under WARN; otherwise the likelier of 1 Medium and 2 High."""
    return np.where(1 - p[:, 0] < WARN, 0, np.where(p[:, 2] > p[:, 1], 2, 1))
