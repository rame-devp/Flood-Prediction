"""Hybrid spatial-temporal flood severity on real flood dates.

One row = one GN division on one Sentinel-1 date. Class = share of its observed land
flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %.

The hybrid is the average of two models that see the same facts:
  deep learning     two branches trained together: a Bi-LSTM over the 30 days of rainfall
                    (Open-Meteo), local river discharge and upstream Mahaweli discharge
                    (GloFAS, modelled) ENDING the day before, and a dense network over the
                    35 factors of the GN plus what the satellite had already shown: how
                    often it flooded, the last picture of the GN and of its DS division,
                    and how old that picture is
  machine learning  LightGBM over the same place facts and the 30 days as 1/3/7/30-day totals

Compared, on the same rows, with each half alone, other machine-learning models, a plain
ANN, the proposal's stacking (LightGBM + Bi-LSTM -> Logistic Regression) and the simple
guess that whatever was flooded in the last picture still is.

Split by time: train <= 2021, validation / stacking 2022-2023, test 2024 onward. The
hybrid was chosen on 2022-2023. One fifth of DS divisions is also never trained on, to
test unseen places.

The early warning is then tested as it is used: 1, 2 and 3 days ahead, with the rain
forecasts that were really available on the issue day (archived by Open-Meteo since 2024)
and river flow held at its last known value. Chances are set on the 2024-2025 forecasts
and checked on 2026; they do not change which villages are warned.

Writes what scripts/live_forecast.py needs: two_branch.keras, lightgbm.txt, scaling.joblib
and village_factors.csv.

Usage:  .venv\\Scripts\\python.exe scripts\\train_real_hybrid.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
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
HYBRID = "Hybrid: LightGBM + two-branch network"
TWO_BRANCH = "Two-branch deep network (Bi-LSTM + dense)"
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
        raw = g.to_numpy()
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
        raw = observed[town].reindex(days).to_numpy().copy()
        for k in range(lead):
            i = LOOKBACK - lead + k
            raw[i, 0] = forecast[town][f"ahead_{k + 1}"].get(days[i], np.nan)
            raw[i, 1:] = raw[LOOKBACK - lead - 1, 1:]
        made[day, town] = raw
    return np.stack([made[key] for key in zip(rows["date"], rows["town"])])


def factors() -> pd.DataFrame:
    """The 35 factors averaged over each GN division's cells (most common value for classes), its DS and nearest town."""
    cells = pd.read_parquet(REAL / "eastern_sl_real_cells.parquet")
    numeric = [c for c in cells.columns if c not in NOT_FACTORS | set(CATEGORICAL)]
    g = cells.groupby("gn_id")
    out = g[numeric].mean()
    for c in CATEGORICAL:
        out[c] = g[c].agg(lambda s: s.mode().iloc[0])
    out["ds"] = g["adm3_name"].first()
    centre = g[["latitude", "longitude"]].mean().to_numpy()
    sites = towns()
    at = np.array([[t["latitude"], t["longitude"]] for t in sites])
    out["town"] = [sites[i]["site"] for i in ((centre[:, None] - at[None]) ** 2).sum(-1).argmin(1)]
    return out


def load_rows(place: pd.DataFrame, keys: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every GN division on every satellite date, and what had been seen 3 days before it."""
    obs = shared.observations()
    obs = obs[obs["gn_id"].isin(place.index)]
    rows = obs.assign(town=obs["gn_id"].map(place["town"])).merge(keys, on=["town", "date"])
    # the history must be what was known when a 3-day forecast was issued, or the answer leaks into the input
    known = shared.known_before(rows.assign(cut=rows["date"] - pd.Timedelta(days=max(LEADS))), obs, place["ds"])
    return rows, known


def two_branch(n_place: int):
    import tensorflow as tf

    seq = tf.keras.layers.Input(shape=(LOOKBACK, 3))
    place = tf.keras.layers.Input(shape=(n_place,))
    t = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32))(seq)
    p = tf.keras.layers.Dense(64, activation="relu")(place)
    p = tf.keras.layers.Dropout(0.3)(p)
    p = tf.keras.layers.Dense(32, activation="relu")(p)
    x = tf.keras.layers.Concatenate()([t, p])
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    out = tf.keras.layers.Dense(3, activation="softmax")(x)
    return tf.keras.Model([seq, place], out)


def train_keras(model, inputs, y, tr, va):
    import tensorflow as tf

    # square-root class weights: full balancing floods the model with false alarms
    counts = np.bincount(y[tr], minlength=3)
    weights = np.sqrt(counts.sum() / (3 * np.maximum(counts, 1)))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    pick = lambda idx: [a[idx] for a in inputs] if len(inputs) > 1 else inputs[0][idx]
    model.fit(pick(tr), y[tr], validation_data=(pick(va), y[va]), epochs=30, batch_size=512,
              class_weight=dict(enumerate(weights)), callbacks=[stop], verbose=2)
    return model


def score(y: np.ndarray, p: np.ndarray) -> dict:
    res = evaluation.classification_metrics(y, p, CLASSES)
    res["flood_pr_auc"] = round(float(average_precision_score(y > 0, 1 - p[:, 0])), 4)
    return res


def alarms(y: np.ndarray, p: np.ndarray) -> dict:
    """Early-warning view: how many flooded village-dates were flagged, and at what cost."""
    wet, said = y > 0, p.argmax(1) > 0
    hit, miss, false = int((wet & said).sum()), int((wet & ~said).sum()), int((~wet & said).sum())
    return {"village_dates": len(y), "flooded": hit + miss, "found": hit, "missed": miss, "false_alarms": false,
            "found_share": round(hit / (hit + miss), 3), "false_alarm_share": round(false / max(hit + false, 1), 3),
            "csi": round(hit / (hit + miss + false), 3), "f1_macro": round(float(f1_score(y, p.argmax(1), average="macro")), 3),
            "flood_auc": round(float(roc_auc_score(wet, 1 - p[:, 0])), 3)}


def main() -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    seqs, keys = sequences()
    place = factors()
    rows, known = load_rows(place, keys)
    land = pd.get_dummies(place.drop(columns=["ds", "town"]), columns=CATEGORICAL, dtype=float)
    static = shared.place_table(rows, land, known)
    raw = seqs[rows["seq"]]

    groups = place["ds"]
    _, held = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(place, groups=groups))
    unseen = rows["gn_id"].isin(place.index[held]).to_numpy()
    year = rows["date"].dt.year.to_numpy()
    tr = np.flatnonzero((year <= 2021) & ~unseen)
    va = np.flatnonzero((year >= 2022) & (year <= 2023) & ~unseen)
    te = np.flatnonzero(year >= 2024)
    y = rows["severity"].to_numpy()

    class_weights = np.sqrt(len(tr) / (3 * np.bincount(y[tr], minlength=3)))
    fill = static.iloc[tr].median().fillna(0)
    fitted = StandardScaler().fit(static.iloc[tr].fillna(fill).to_numpy())
    seen, totals = np.log1p(raw[tr]).reshape(-1, 3), shared.weather_totals(raw[tr])
    bundle = {"sequence_mean": seen.mean(0), "sequence_std": seen.std(0), "class_weights": class_weights,
              "totals_mean": totals.mean(0), "totals_std": totals.std(0), "place_columns": list(static.columns),
              "place_fill": fill, "place_mean": fitted.mean_, "place_scale": fitted.scale_}
    X_seq = shared.scale_sequence(raw, bundle)
    X_place = shared.scale_place(static, bundle)
    X_flat = shared.flat_inputs(raw, X_place, bundle)

    probs = {}
    weight = class_weights[y[tr]]
    ml = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20,
                                                random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                                   random_state=SEED, verbosity=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=5, min_child_weight=20,
                                 objective="multi:softprob", random_state=SEED, n_jobs=-1),
    }
    for name, model in ml.items():
        print(f"training {name}", flush=True)
        model.fit(X_flat[tr], y[tr], sample_weight=weight)
        probs[name] = model.predict_proba(X_flat)

    print("training ANN", flush=True)
    ann = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_flat.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(3, activation="softmax")])
    train_keras(ann, [X_flat], y, tr, va)
    probs["ANN (deep learning)"] = ann.predict(X_flat, batch_size=8192, verbose=0)

    print("training Bi-LSTM (weather only)", flush=True)
    lstm = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(LOOKBACK, 3)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32)),
        tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(3, activation="softmax")])
    train_keras(lstm, [X_seq], y, tr, va)
    probs["Bi-LSTM, weather only"] = lstm.predict(X_seq, batch_size=8192, verbose=0)

    # proposal's stacking: the combiner learns on 2022-2023 from the two specialists
    place_only = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                                random_state=SEED, verbosity=-1).fit(X_place[tr], y[tr], sample_weight=weight)
    stack_X = np.log(np.clip(np.hstack([place_only.predict_proba(X_place), probs["Bi-LSTM, weather only"]]),
                             1e-6, 1))
    # weighted like the other models: unweighted, it answered "Low" for every row
    va_weight = np.sqrt(len(va) / (3 * np.bincount(y[va], minlength=3)))[y[va]]
    meta = LogisticRegression(max_iter=2000).fit(stack_X[va], y[va], sample_weight=va_weight)
    probs["Hybrid: stacked (LightGBM + Bi-LSTM)"] = meta.predict_proba(stack_X)

    print("training two-branch network", flush=True)
    model = two_branch(X_place.shape[1])
    train_keras(model, [X_seq, X_place], y, tr, va)
    trees = ml["LightGBM"].booster_
    predict = lambda sequence, facts: shared.predict(model, trees, sequence, facts, bundle)
    probs[TWO_BRANCH] = model.predict([X_seq, X_place], batch_size=8192, verbose=0)
    probs[HYBRID] = predict(raw, X_place)
    probs[GUESS] = np.eye(3)[np.digitize(known["last_share"], shared.CUTS)]

    test_unseen = te[unseen[te]]
    results = {name: {"validation_2022_2023": score(y[va], p[va]), "test_2024_on": score(y[te], p[te]),
                      "unseen_places_2024_on": score(y[test_unseen], p[test_unseen])} for name, p in probs.items()}

    # the early warning exactly as it would have been issued, 1 to 3 days ahead
    issued = {lead: issued_sequences(rows.iloc[te], lead) for lead in LEADS}
    ok = ~np.any([np.isnan(days).any((1, 2)) for days in issued.values()], axis=0)
    when, truth = rows["date"].iloc[te][ok], y[te][ok]
    ahead = {lead: predict(days[ok], X_place[te][ok]) for lead, days in issued.items()}
    guess = probs[GUESS][te][ok]
    periods = {"all": np.ones(ok.sum(), bool), "december_2026": (when >= "2026-12-01").to_numpy()}
    forecast_test = {"from": str(when.min().date()), "to": str(when.max().date()),
                     "december_dates": sorted({str(d.date()) for d in when[periods["december_2026"]]})}
    for period, use in periods.items():
        forecast_test[period] = {f"{lead}_days_ahead": alarms(truth[use], p[use]) for lead, p in ahead.items()}
        forecast_test[period]["simple_guess"] = alarms(truth[use], guess[use])
    level = ahead[3].argmax(1)
    forecast_test["levels_3_days_ahead"] = {c: {
        "village_dates": int((level == i).sum()), "flooded": round(float((truth[level == i] > 0).mean()), 3),
        "flooded_a_quarter_or_more": round(float((truth[level == i] == 2).mean()), 3)} for i, c in enumerate(CLASSES)}

    # chances shown to people: set on the forecasts of 2024-2025, checked on 2026
    odds = {lead: shared.flood_odds(p, class_weights) for lead, p in ahead.items()}
    early = (when < "2026-01-01").to_numpy()
    fit = LogisticRegression(C=1e6).fit(np.concatenate([o[early] for o in odds.values()])[:, None],
                                        np.tile(truth[early] > 0, len(LEADS)))
    bundle["calibration"] = (float(fit.coef_[0, 0]), float(fit.intercept_[0]))
    said = shared.chances(ahead[3][~early], bundle)
    bands = pd.cut(said, [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1], include_lowest=True)
    check = pd.DataFrame({"band": bands.astype(str), "said": said, "flooded": truth[~early] > 0})
    check = check.groupby("band").agg(village_dates=("said", "size"), said=("said", "mean"), happened=("flooded", "mean"))
    forecast_test["chance_check_2026_3_days_ahead"] = check.sort_values("said").round(3).reset_index().to_dict("records")

    # which inputs matter to the hybrid: shuffle one group at a time on the test rows
    sample = np.random.default_rng(SEED).choice(te, size=min(20000, len(te)), replace=False)
    macro = lambda s, p: f1_score(y[sample], predict(s, p).argmax(1), average="macro")
    base = macro(raw[sample], X_place[sample])
    order = np.random.default_rng(SEED).permutation(len(sample))
    importance = {"weather sequence (rain, river)": base - macro(raw[sample][order], X_place[sample])}
    for i, name in enumerate(static.columns):
        shuffled = X_place[sample].copy()
        shuffled[:, i] = shuffled[order, i]
        importance[name] = base - macro(raw[sample], shuffled)

    out = {
        "status": "hybrid spatial-temporal severity on real satellite flood dates",
        "classes": "share of observed GN land flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %",
        "data_through": str(rows["date"].max().date()),
        "factors": [c for c in place.columns if c not in ("ds", "town")],
        "rows": {"train (<=2021)": len(tr), "validation (2022-2023)": len(va), "test (2024 on)": len(te),
                 "test, unseen places": len(test_unseen)},
        "test_class_counts": {c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)},
        "results": results,
        "forecast_test": forecast_test,
        "hybrid_permutation_importance": {k: round(float(v), 4) for k, v in
                                          sorted(importance.items(), key=lambda kv: -kv[1])},
        "limitations": [
            "GN divisions on the same date share the weather, so rows are not independent.",
            "Rainfall and discharge come from the nearest of six towns; discharge is modelled, not gauged.",
            "Flooding that drains between satellite passes is missed, and a flooded paddy field may be normal irrigation.",
            "Dense towns and forest are left out: the radar cannot see flooding there.",
            "Static land factors are current maps, applied to all years.",
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    table = pd.DataFrame([{"model": n, "test_set": s, **{k: r[k] for k in (
        "accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood", "flood_pr_auc", "brier_multiclass")}}
        for n, both in results.items() for s, r in both.items()])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    model.save(OUT / "two_branch.keras")
    trees.save_model(OUT / "lightgbm.txt")
    joblib.dump(bundle, OUT / "scaling.joblib")
    villages = land.loc[land.index.isin(rows["gn_id"])]
    villages.join(place[["ds", "town"]]).to_csv(OUT / "village_factors.csv")
    print(table.to_string(index=False))
    print(json.dumps(forecast_test, indent=1))


if __name__ == "__main__":
    main()
