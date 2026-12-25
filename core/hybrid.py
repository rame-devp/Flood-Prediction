"""The hybrid model's inputs and answer, shared by training (scripts/train_real_hybrid.py)
and live use (scripts/live_forecast.py), so the live forecast works exactly as it was tested.

The hybrid is the plain average of a deep network (Bi-LSTM for the weather + dense
layers for the place) and a machine-learning model (LightGBM).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
AGE_DAYS = (5, 60)  # age of the last picture; training passes are never closer than 5 days


def observations() -> pd.DataFrame:
    """Every usable satellite look at every GN division, with its flood history so far."""
    parts = [pd.read_csv(p, parse_dates=["date"]) for p in (RECORD_CSV, PASSES_CSV) if p.exists()]
    columns = ["date", "gn_id", "observed_cells", "flooded_cells"]
    obs = pd.concat([p[columns] for p in parts]).drop_duplicates(["date", "gn_id"], keep="last")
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


def known_before(targets: pd.DataFrame, obs: pd.DataFrame, ds: pd.Series) -> pd.DataFrame:
    """What the satellite had already shown, using only passes before each row's `cut` day.

    targets needs gn_id, date (the day being predicted) and cut. ds maps gn_id to its DS division.
    """
    q = targets[["gn_id", "date", "cut"]].astype({"date": "datetime64[ns]", "cut": "datetime64[ns]"})
    q = q.assign(ds=q["gn_id"].map(ds), row=np.arange(len(q))).sort_values("cut")
    own = obs[["gn_id", "date", "share", "flood_rate"]].rename(columns={"date": "seen"}).sort_values("seen")
    area = obs.assign(ds=obs["gn_id"].map(ds)).groupby(["ds", "date"])[["flooded_cells", "observed_cells"]].sum()
    area = (area["flooded_cells"] / area["observed_cells"]).rename("ds_share").reset_index()
    area = area.rename(columns={"date": "ds_seen"}).sort_values("ds_seen")
    options = {"left_on": "cut", "allow_exact_matches": False}
    q = pd.merge_asof(q, own, right_on="seen", by="gn_id", **options)
    q = pd.merge_asof(q, area, right_on="ds_seen", by="ds", **options).sort_values("row")
    age = (q["date"] - q["seen"]).dt.days.fillna(AGE_DAYS[1]).clip(*AGE_DAYS)
    return pd.DataFrame({"past_flood_rate": q["flood_rate"].fillna(0), "last_share": q["share"].fillna(0),
                         "last_age_days": age, "ds_last_share": q["ds_share"].fillna(0)}).set_axis(targets.index)


def place_table(rows: pd.DataFrame, factors: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """One line per village and day: land factors, satellite history and season (unscaled)."""
    angle = rows["date"].dt.dayofyear * 2 * np.pi / 365.25
    table = rows[["gn_id"]].join(factors, on="gn_id").drop(columns="gn_id").join(known)
    return table.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))


def scale_place(table: pd.DataFrame, bundle: dict) -> np.ndarray:
    filled = table[bundle["place_columns"]].fillna(bundle["place_fill"])
    return ((filled.to_numpy() - bundle["place_mean"]) / bundle["place_scale"]).astype("float32")


def scale_sequence(raw: np.ndarray, bundle: dict) -> np.ndarray:
    """raw: (rows, 30 days, [rain mm, local river m3/s, Mahaweli m3/s])."""
    return ((np.log1p(raw) - bundle["sequence_mean"]) / bundle["sequence_std"]).astype("float32")


def weather_totals(raw: np.ndarray) -> np.ndarray:
    """The same 30 days as six numbers for the machine-learning models: rain 1/3/7/30 d and both rivers."""
    rain = raw[:, :, 0]
    return np.column_stack([rain[:, -1], rain[:, -3:].sum(1), rain[:, -7:].sum(1), rain.sum(1), raw[:, -1, 1:]])


def flat_inputs(raw: np.ndarray, place: np.ndarray, bundle: dict) -> np.ndarray:
    totals = (weather_totals(raw) - bundle["totals_mean"]) / bundle["totals_std"]
    return np.hstack([place, totals]).astype("float32")


def predict(network, trees, raw: np.ndarray, place: np.ndarray, bundle: dict) -> np.ndarray:
    """Low / Medium / High scores of the hybrid. place is already scaled, raw is not."""
    deep = network.predict([scale_sequence(raw, bundle), place], batch_size=8192, verbose=0)
    return (deep + trees.predict(flat_inputs(raw, place, bundle))) / 2


def flood_odds(p: np.ndarray, class_weights: np.ndarray) -> np.ndarray:
    """Log-odds of flooding (Medium or High), with the class weights used in training undone."""
    q = p / class_weights
    wet = np.clip(1 - q[:, 0] / q.sum(1), 1e-6, 1 - 1e-6)
    return np.log(wet / (1 - wet))


def chances(p: np.ndarray, bundle: dict) -> np.ndarray:
    """Chance that at least 5 % of the village's land is under water.

    Set on the real 1-3 day forecasts of 2024-2025 and checked on 2026 (metrics.json, chance_check).
    """
    a, b = bundle["calibration"]
    return 1 / (1 + np.exp(-(a * flood_odds(p, bundle["class_weights"]) + b)))
