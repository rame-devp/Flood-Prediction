"""Hybrid spatial-temporal flood severity on real flood dates.

One row = one GN division on one Sentinel-1 date. Class = share of its observed land
flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %.

The hybrid is the average of two models that see the same facts:
  deep learning     two branches trained together: a Bi-LSTM over the 30 days of rainfall
                    (Open-Meteo), local river discharge and upstream Mahaweli discharge
                    (GloFAS, modelled) ENDING the day before, and a dense network over the
                    35 factors of the GN plus what the satellite had already shown: how
                    often it flooded, its last pictures, and the last pictures of its ten
                    nearest neighbours, its DS division and the whole region
  machine learning  LightGBM over the same place facts and the 30 days as totals and peaks

Compared, on the same rows, with each half alone, other machine-learning models, a plain
ANN, the proposal's stacking (LightGBM + Bi-LSTM -> Logistic Regression) and the simple
guess that whatever was flooded in the last picture still is.

Tested forward in time, the way it is used: every year is predicted by models that learned
only from the years before it. Every choice (inputs, settings, the hybrid itself, the 25 %
warning line) was made on 2019-2023. 2024 onward is the test.

The early warning is then tested as it is used: 1, 2 and 3 days ahead, with the rain
forecasts that were really available on the issue day (archived by Open-Meteo since 2024)
and river flow held at its last known value.

Last, the models for the site learn from every picture up to the newest. Writes what
scripts/live_forecast.py needs: two_branch.keras, lightgbm.txt, scaling.joblib and
village_factors.csv.

Usage:  .venv\\Scripts\\python.exe scripts\\train_real_hybrid.py     (about an hour on a laptop)
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from core import evaluation, hybrid as shared  # noqa: E402
from core.hybrid import CLASSES, LOOKBACK, MANAMPITIYA, MODEL_DIR as OUT  # noqa: E402
from fetch_daily_hydrology import _get_json, glofas_daily, open_meteo_era5_daily, towns  # noqa: E402

REAL = ROOT / "data" / "real"
DAILY = ROOT / "data" / "daily"
RAIN_CSV = DAILY / "openmeteo_daily_rainfall.csv"
FORECAST_CSV = DAILY / "openmeteo_rain_forecasts.csv"
UPSTREAM_CSV = DAILY / "mahaweli_upstream_discharge.csv"
PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast?"
SEED = 42
LEADS = (1, 2, 3)
FIRST_YEAR, CHOSEN_ON, TEST_FROM = 2018, (2019, 2023), 2024  # 2018 only teaches the stacking
ROUNDS = 3  # training rounds of every network; on 2019-2023 fewer was too few, and more learned old floods by heart
COPIES = 3  # networks trained from different random starts and averaged: one alone was sometimes unlucky
HYBRID = "Hybrid: LightGBM + two-branch network"
TWO_BRANCH = "Two-branch deep network (Bi-LSTM + dense)"
STACKED = "Hybrid: stacked (LightGBM + Bi-LSTM)"
GUESS = "Simple guess: same as the last satellite picture"
CATEGORICAL = ["landcover_class", "soil_wrb_class"]
NOT_FACTORS = {"cell_row", "cell_col", "latitude", "longitude", "district", "gn_id", "gfm_observations",
               "flood_days", "ever_flooded", "severity", "block_10km", "adm4_name", "adm4_pcode",
               "adm3_name", "adm3_pcode", "water_pct"}


def rainfall() -> pd.DataFrame:
    """Open-Meteo daily rain per town, 2015 to the latest day available (cached)."""
    if not RAIN_CSV.exists():
        end = date.today() - timedelta(days=1)
        parts = [open_meteo_era5_daily(t["latitude"], t["longitude"], date(2015, 1, 1), end).assign(site=t["site"])
                 for t in towns()]
        pd.concat(parts)[["site", "date", "rainfall_mm"]].to_csv(RAIN_CSV, index=False)
    return pd.read_csv(RAIN_CSV, parse_dates=["date"])


def rain_forecasts() -> pd.DataFrame:
    """Each day's rain as it had been forecast 1, 2 and 3 days earlier, from 2024 (cached)."""
    if not FORECAST_CSV.exists():
        parts, end = [], date.today() - timedelta(days=1)
        for t in towns():
            for year in range(2024, end.year + 1):  # the archive starts on 19 January 2024
                hours = pd.DataFrame(_get_json(PREVIOUS_RUNS + urlencode({
                    "latitude": t["latitude"], "longitude": t["longitude"], "timezone": "Asia/Colombo",
                    "hourly": ",".join(f"precipitation_previous_day{k}" for k in LEADS),
                    "start_date": max(date(year, 1, 1), date(2024, 1, 22)), "end_date": min(date(year, 12, 31), end),
                }))["hourly"])
                days = hours.drop(columns="time").groupby(hours["time"].str[:10]).sum(min_count=24)
                parts.append(days.set_axis([f"ahead_{k}" for k in LEADS], axis=1).rename_axis("date").reset_index()
                             .assign(site=t["site"]))
        pd.concat(parts)[["site", "date"] + [f"ahead_{k}" for k in LEADS]].round(2).to_csv(FORECAST_CSV, index=False)
    return pd.read_csv(FORECAST_CSV, parse_dates=["date"])


def upstream() -> pd.DataFrame:
    """Modelled (GloFAS) Mahaweli discharge at Manampitiya (cached)."""
    if not UPSTREAM_CSV.exists():
        frame = glofas_daily(*MANAMPITIYA, date(2015, 1, 1), date.today() - timedelta(days=1))
        frame.to_csv(UPSTREAM_CSV, index=False)
    frame = pd.read_csv(UPSTREAM_CSV, parse_dates=["date"])
    return frame.rename(columns={"discharge_m3s": "upstream_m3s"})[["date", "upstream_m3s"]]


def daily_weather() -> dict[str, pd.DataFrame]:
    """Per town: daily rain, local and Mahaweli discharge."""
    flow = pd.read_csv(DAILY / "glofas_daily_discharge.csv", parse_dates=["date"])
    df = rainfall().merge(flow[["site", "date", "discharge_m3s"]], on=["site", "date"]).merge(upstream(), on="date")
    return {site: g.set_index("date")[["rainfall_mm", "discharge_m3s", "upstream_m3s"]].asfreq("D")
            for site, g in df.groupby("site")}


def sequences() -> tuple[np.ndarray, pd.DataFrame]:
    """Per town and day t: rain, local and Mahaweli discharge for days t-30 .. t-1."""
    seqs, keys = [], []
    for site, g in daily_weather().items():
        raw = g.to_numpy("float32")
        for i in range(LOOKBACK, len(g) + 1):
            if not np.isnan(raw[i - LOOKBACK:i]).any():
                seqs.append(raw[i - LOOKBACK:i])
                keys.append((site, g.index[i - 1] + pd.Timedelta(days=1), len(keys)))
    return np.stack(seqs), pd.DataFrame(keys, columns=["town", "date", "seq"])


def issued_sequences(rows: pd.DataFrame, lead: int) -> np.ndarray:
    """The same 30 days as they stood `lead` days earlier: forecast rain from the issue day on.

    Past river forecasts are not archived, so flow is held at its last known value. NaN = no archived forecast.
    """
    observed = daily_weather()
    forecast = {site: g.set_index("date") for site, g in rain_forecasts().groupby("site")}
    made = {}
    for day, town in rows[["date", "town"]].drop_duplicates().itertuples(index=False):
        days = pd.date_range(day - pd.Timedelta(days=LOOKBACK), day - pd.Timedelta(days=1))
        raw = observed[town].reindex(days).to_numpy("float32").copy()
        for k in range(lead):
            i = LOOKBACK - lead + k
            raw[i, 0] = forecast[town][f"ahead_{k + 1}"].get(days[i], np.nan)
            raw[i, 1:] = raw[LOOKBACK - lead - 1, 1:]
        made[day, town] = raw
    return np.stack([made[key] for key in zip(rows["date"], rows["town"])])


def factors() -> pd.DataFrame:
    """The 35 factors averaged over each GN division's cells (most common value for classes), its DS, centre and nearest town."""
    cells = pd.read_parquet(REAL / "eastern_sl_real_cells.parquet")
    numeric = [c for c in cells.columns if c not in NOT_FACTORS | set(CATEGORICAL)]
    g = cells.groupby("gn_id")
    out = g[numeric].mean()
    for c in CATEGORICAL:
        out[c] = g[c].agg(lambda s: s.mode().iloc[0])
    out["ds"] = g["adm3_name"].first()
    out[["latitude", "longitude"]] = g[["latitude", "longitude"]].mean()
    sites = towns()
    at = np.array([[t["latitude"], t["longitude"]] for t in sites])
    out["town"] = [sites[i]["site"] for i in ((out[["latitude", "longitude"]].to_numpy()[:, None] - at[None]) ** 2).sum(-1).argmin(1)]
    return out


def load_rows(obs: pd.DataFrame, place: pd.DataFrame, keys: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every GN division on every satellite date, and what had been seen 3 days before it."""
    rows = obs.assign(town=obs["gn_id"].map(place["town"])).merge(keys, on=["town", "date"])
    # the history must be what was known when a 3-day forecast was issued, or the answer leaks into the input
    return rows, shared.known_before(rows.assign(cut=rows["date"] - pd.Timedelta(days=max(LEADS))), obs, place)


def examples():
    """Every village-date with its two inputs, the facts about the place and the 30 days of weather, and the tables behind them."""
    seqs, keys = sequences()
    obs, place = shared.observations(), factors()
    place = place[place.index.isin(obs["gn_id"])]
    rows, known = load_rows(obs[obs["gn_id"].isin(place.index)], place, keys)
    land = pd.get_dummies(place.drop(columns=shared.PLACE_COLUMNS), columns=CATEGORICAL, dtype=float)
    return rows, known, shared.place_table(rows, land, known), seqs[rows["seq"]], place, land


def scaling(static: pd.DataFrame, raw: np.ndarray) -> dict:
    """What puts every input on the same scale, learned from the training rows only."""
    days, fill = np.log1p(raw).reshape(-1, 3), static.median().fillna(0)
    bundle = {"sequence_mean": days.mean(0, dtype=float), "sequence_std": days.std(0, dtype=float),
              "place_columns": list(static.columns), "place_fill": fill, "facts_mean": 0, "facts_std": 1}
    facts = np.hstack([static.fillna(fill).to_numpy(), np.log1p(shared.weather_totals(raw))])
    return bundle | {"facts_mean": facts.mean(0), "facts_std": facts.std(0) + 1e-6}


def two_branch(n_place: int):
    from tensorflow.keras import Model, layers

    days, place = layers.Input((LOOKBACK, 3)), layers.Input((n_place,))
    t = layers.Dropout(0.3)(layers.Bidirectional(layers.LSTM(32))(days))
    p = layers.Dropout(0.3)(layers.Dense(64, activation="relu")(place))
    p = layers.Dense(32, activation="relu")(p)
    x = layers.Dropout(0.3)(layers.Concatenate()([t, p]))
    x = layers.Dense(32, activation="relu")(x)
    return Model([days, place], layers.Dense(3, activation="softmax")(x))


def train_keras(model, inputs, y: np.ndarray):
    """Floods are 2 % of the rows, so they count more while training; the last layer then takes that
    extra weight out again, so that the answers are real chances."""
    import tensorflow as tf

    weights = np.sqrt(len(y) / (3 * np.bincount(y, minlength=3)))
    # ema: the network kept is the running average of its last ~100 steps, which is steadier than any single step
    model.compile(tf.keras.optimizers.Adam(use_ema=True, ema_momentum=0.99), "sparse_categorical_crossentropy")
    model.fit(inputs, y, epochs=ROUNDS, batch_size=512, class_weight=dict(enumerate(weights)), verbose=0)
    kernel, bias = model.layers[-1].get_weights()
    model.layers[-1].set_weights([kernel, bias - np.log(weights)])
    return model


def boosted_trees():
    # many small, strongly restrained trees: larger ones learned single villages and dates by heart
    return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=800, reg_lambda=50,
                          colsample_bytree=0.3, subsample=0.6, subsample_freq=1, random_state=SEED, verbosity=-1)


def fit_hybrid(static: pd.DataFrame, raw: np.ndarray, y: np.ndarray):
    """Both halves of the hybrid, learned from these rows, and the scaling they need."""
    from tensorflow.keras import Model, layers

    bundle = scaling(static, raw)
    facts, n = shared.scale_facts(static, raw, bundle), static.shape[1]
    days, place = shared.scale_sequence(raw, bundle), facts[:, :n]
    copies = [train_keras(two_branch(n), [days, place], y) for _ in range(COPIES)]
    ask = [layers.Input((LOOKBACK, 3)), layers.Input((n,))]
    network = Model(ask, layers.Average()([copy(ask) for copy in copies]))
    return network, boosted_trees().fit(facts, y).booster_, bundle


def score(y: np.ndarray, p: np.ndarray) -> dict:
    res = evaluation.classification_metrics(y, p, CLASSES, y_pred=shared.levels(p))
    res["flood_pr_auc"] = round(float(average_precision_score(y > 0, 1 - p[:, 0])), 4)
    return res


def alarms(y: np.ndarray, p: np.ndarray) -> dict:
    """Early-warning view: how many flooded village-dates were warned, at what cost, and how often "expected" was right."""
    level, sure = shared.levels(p), 1 - p[:, 0] >= shared.EXPECTED
    wet, said = y > 0, level > 0
    hit, miss, false = int((wet & said).sum()), int((wet & ~said).sum()), int((~wet & said).sum())
    return {"village_dates": len(y), "flooded": hit + miss, "found": hit, "missed": miss, "false_alarms": false,
            "found_share": round(hit / (hit + miss), 3), "false_alarm_share": round(false / max(hit + false, 1), 3),
            "expected": int(sure.sum()), "expected_flooded": int((sure & wet).sum()),
            "csi": round(hit / (hit + miss + false), 3), "f1_macro": round(float(f1_score(y, level, average="macro")), 3),
            "flood_auc": round(float(roc_auc_score(wet, 1 - p[:, 0])), 3)}


def region_check(rows: pd.DataFrame, y: np.ndarray, p: np.ndarray, place: pd.DataFrame) -> dict:
    """How the warnings did for the region: on dates with 3 or more villages expected to flood, did 3 or more flood?
    And how many of the false alarms were near misses?"""
    chance, wet = 1 - p[:, 0], y > 0
    days = pd.DataFrame({"date": rows["date"].to_numpy(), "expected": chance >= shared.EXPECTED, "wet": wet}).groupby("date").sum()
    sure = days[days["expected"] >= 3]
    km = place.loc[rows["gn_id"], ["latitude", "longitude"]].to_numpy() * [110.6, 109.6]
    near, false = np.zeros(len(y), bool), (chance >= shared.WARN) & ~wet
    for same_day in rows.reset_index(drop=True).groupby("date").indices.values():
        flooded = same_day[wet[same_day]]
        if len(flooded):
            near[same_day] = cKDTree(km[flooded]).query(km[same_day])[0] <= 5
    return {"dates": len(days), "dates_with_3_or_more_flooded": int((days["wet"] >= 3).sum()),
            "dates_with_3_or_more_expected": len(sure), "of_these_with_3_or_more_flooded": int((sure["wet"] >= 3).sum()),
            "false_alarms_within_5_km_of_a_flood": round(float(near[false].mean()), 3)}


def early_warning_test(rows: pd.DataFrame, y: np.ndarray, ahead: dict, guess: np.ndarray, place: pd.DataFrame) -> dict:
    """The forecasts as they would have been issued 1, 2 and 3 days ahead, against what the satellite then saw."""
    when = rows["date"]
    periods = {"all": np.ones(len(y), bool), "december_2026": (when >= "2026-12-01").to_numpy()}
    out = {"from": str(when.min().date()), "to": str(when.max().date()),
           "december_dates": sorted({str(d.date()) for d in when[periods["december_2026"]]})}
    for period, use in periods.items():
        out[period] = {f"{lead}_days_ahead": alarms(y[use], p[use]) for lead, p in ahead.items()}
        out[period]["simple_guess"] = alarms(y[use], guess[use])
    out["region_3_days_ahead"] = region_check(rows, y, ahead[3], place)
    level, chance = shared.levels(ahead[3]), 1 - ahead[3][:, 0]
    out["levels_3_days_ahead"] = {c: {
        "village_dates": int((level == i).sum()), "flooded": round(float((y[level == i] > 0).mean()), 3),
        "flooded_a_quarter_or_more": round(float((y[level == i] == 2).mean()), 3)} for i, c in enumerate(CLASSES)}
    bands = pd.cut(chance, [0, 0.05, 0.1, shared.WARN, shared.EXPECTED, 0.7, 1], include_lowest=True)
    check = pd.DataFrame({"band": bands.astype(str), "said": chance, "flooded": y > 0})
    check = check.groupby("band").agg(village_dates=("said", "size"), said=("said", "mean"), happened=("flooded", "mean"))
    out["chance_check_3_days_ahead"] = check.sort_values("said").round(3).reset_index().to_dict("records")
    return out


def importance(network, trees, bundle, static: pd.DataFrame, raw: np.ndarray, y: np.ndarray, land: list[str]) -> dict:
    """What the hybrid leans on: how much flood skill (PR-AUC) is lost when one kind of input is shuffled."""
    order = np.random.default_rng(SEED).permutation(len(y))
    ask = lambda table, days: average_precision_score(
        y > 0, 1 - shared.predict(network, trees, days, shared.scale_facts(table, days, bundle), bundle)[:, 0])

    def shuffled(columns=(), channels=()):
        table, days = static.copy(), raw.copy()
        table[list(columns)] = static[list(columns)].to_numpy()[order]
        days[:, :, list(channels)] = raw[order][:, :, list(channels)]
        return ask(table, days)

    around = [c for c in static if c.startswith(("ds_", "neighbours_", "region_"))]
    own = [c for c in static if c not in land and c not in around and c not in ("past_flood_rate", "season_sin", "season_cos")]
    groups = {"Rain, last 30 days": {"channels": [0]}, "River flow, last 30 days": {"channels": [1, 2]},
              "The village in its last satellite pictures": {"columns": own},
              "Neighbours and region in their last pictures": {"columns": around},
              "How often the village flooded before": {"columns": ["past_flood_rate"]},
              "The 35 land factors": {"columns": land}, "Time of year": {"columns": ["season_sin", "season_cos"]}}
    base = ask(static, raw)
    lost = {name: round(float(base - shuffled(**group)), 4) for name, group in groups.items()}
    return dict(sorted(lost.items(), key=lambda kv: -kv[1]))


def main() -> None:
    import tensorflow as tf
    from tensorflow.keras import Sequential, layers

    tf.keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, known, static, raw, place, land = examples()
    year, y, n = rows["date"].dt.year.to_numpy(), rows["severity"].to_numpy(), static.shape[1]

    test = np.flatnonzero(year >= TEST_FROM)
    issued = {lead: issued_sequences(rows.iloc[test], lead) for lead in LEADS}
    ahead = {lead: np.full((len(test), 3), np.nan) for lead in LEADS}
    probs = defaultdict(lambda: np.full((len(y), 3), np.nan))
    specialists = np.full((len(y), 6), np.nan)
    for now in range(FIRST_YEAR, year.max() + 1):
        past, this = np.flatnonzero(year < now), np.flatnonzero(year == now)
        print(f"{now}: learning from {len(past):,} village-dates up to {now - 1}", flush=True)
        network, trees, bundle = fit_hybrid(static.iloc[past], raw[past], y[past])
        X_past, X = (shared.scale_facts(static.iloc[i], raw[i], bundle) for i in (past, this))
        days_past, days = (shared.scale_sequence(raw[i], bundle) for i in (past, this))
        probs[HYBRID][this] = shared.predict(network, trees, raw[this], X, bundle)
        probs[TWO_BRANCH][this] = network.predict([days, X[:, :n]], batch_size=8192, verbose=0)
        probs["LightGBM"][this] = trees.predict(X)
        probs[GUESS][this] = np.eye(3)[np.digitize(known["last_share"].iloc[this], shared.CUTS)]
        for name, model in {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20,
                                                    random_state=SEED, n_jobs=-1),
            "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, min_child_weight=20,
                                     objective="multi:softprob", random_state=SEED, n_jobs=-1),
        }.items():
            probs[name][this] = model.fit(X_past, y[past]).predict_proba(X)
        ann = Sequential([layers.Input((X.shape[1],)), layers.Dense(64, activation="relu"), layers.Dense(32, activation="relu"),
                          layers.Dense(16, activation="relu"), layers.Dense(3, activation="softmax")])
        probs["ANN (deep learning)"][this] = train_keras(ann, X_past, y[past]).predict(X, batch_size=8192, verbose=0)
        lstm = Sequential([layers.Input((LOOKBACK, 3)), layers.Bidirectional(layers.LSTM(32)),
                           layers.Dense(16, activation="relu"), layers.Dense(3, activation="softmax")])
        weather_only = train_keras(lstm, days_past, y[past]).predict(days, batch_size=8192, verbose=0)
        probs["Bi-LSTM, weather only"][this] = weather_only

        # the proposal's stacking: the combiner learns from both specialists' answers on earlier unseen years
        place_only = boosted_trees().fit(X_past[:, :n], y[past]).predict_proba(X[:, :n])
        specialists[this] = np.log(np.clip(np.hstack([place_only, weather_only]), 1e-6, 1))
        if now > FIRST_YEAR:
            earlier = np.flatnonzero((year >= FIRST_YEAR) & (year < now))
            meta = LogisticRegression(max_iter=2000).fit(specialists[earlier], y[earlier])
            probs[STACKED][this] = meta.predict_proba(specialists[this])

        # the early warning exactly as it would have been issued, 1 to 3 days ahead
        if now >= TEST_FROM:
            use = year[test] == now
            for lead, forecast in issued.items():
                facts = shared.scale_facts(static.iloc[this], forecast[use], bundle)
                ahead[lead][use] = shared.predict(network, trees, forecast[use], facts, bundle)

    choice = (year >= CHOSEN_ON[0]) & (year <= CHOSEN_ON[1])
    results = {name: {"chosen_on_2019_2023": score(y[choice], p[choice]), "test_2024_on": score(y[test], p[test])}
               for name, p in probs.items()}
    results = dict(sorted(results.items(), key=lambda kv: -kv[1]["chosen_on_2019_2023"]["flood_pr_auc"]))

    # days without an archived rain forecast cannot be tested; the network answers even then, so look at the rain itself
    ok = ~np.any([np.isnan(days).any((1, 2)) for days in issued.values()], axis=0)
    forecast_test = early_warning_test(rows.iloc[test][ok], y[test][ok], {lead: p[ok] for lead, p in ahead.items()},
                                       probs[GUESS][test][ok], place)

    out = {
        "status": "hybrid spatial-temporal severity on real satellite flood dates",
        "classes": "share of observed GN land flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %",
        "warned_from_chance": shared.WARN, "expected_from_chance": shared.EXPECTED,
        "data_through": str(rows["date"].max().date()),
        "factors": [c for c in place.columns if c not in shared.PLACE_COLUMNS],
        "rows": {"all": len(y), "chosen_on_2019_2023": int(choice.sum()), "test_2024_on": len(test)},
        "test_class_counts": {c: int((y[test] == i).sum()) for i, c in enumerate(CLASSES)},
        "results": results,
        "forecast_test": forecast_test,
        "hybrid_permutation_importance": importance(network, trees, bundle, static.iloc[this], raw[this], y[this], list(land)),
        "limitations": [
            "GN divisions on the same date share the weather, so rows are not independent.",
            "Rainfall and discharge come from the nearest of six towns; discharge is modelled, not gauged.",
            "Flooding that drains between satellite passes is missed, and a flooded paddy field may be normal irrigation.",
            "Dense towns and forest are left out: the radar cannot see flooding there.",
            "Static land factors are current maps, applied to all years.",
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    table = pd.DataFrame([{"model": name, "years": years, **{k: r[k] for k in (
        "accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood", "flood_pr_auc", "brier_multiclass")}}
        for name, both in results.items() for years, r in both.items()])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(table.to_string(index=False), json.dumps(forecast_test, indent=1), sep="\n", flush=True)

    print(f"for the site: learning from all {len(y):,} village-dates", flush=True)
    network, trees, bundle = fit_hybrid(static, raw, y)
    network.save(OUT / "two_branch.keras")
    trees.save_model(OUT / "lightgbm.txt")
    joblib.dump(bundle, OUT / "scaling.joblib")
    land.join(place[shared.PLACE_COLUMNS]).to_csv(OUT / "village_factors.csv")


if __name__ == "__main__":
    main()
