"""Hybrid spatial-temporal flood severity on real flood dates.

One row = one GN division on one Sentinel-1 date. Class = share of its observed land
flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %.

Deep learning hybrid (two branches, trained together):
  time   Bi-LSTM over the 30 days of rainfall (Open-Meteo), local river discharge and
         upstream Mahaweli discharge (GloFAS, modelled) ENDING the day before
  place  dense network over the 35 factors of the GN plus how often it flooded
         on EARLIER radar dates

Compared, on the same rows, with machine-learning models, a plain ANN and the
proposal's stacking (LightGBM + Bi-LSTM -> Logistic Regression).

Split by time: train <= 2021, validation / stacking 2022-2023, test 2024 onward.
One fifth of DS divisions is also never trained on, to test unseen places.

Usage:  .venv\\Scripts\\python.exe scripts\\train_real_hybrid.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from core import evaluation  # noqa: E402
from fetch_daily_hydrology import glofas_daily, open_meteo_era5_daily, towns  # noqa: E402

OUT = ROOT / "experiments" / "real_hybrid"
REAL = ROOT / "data" / "real"
DAILY = ROOT / "data" / "daily"
RAIN_CSV = DAILY / "openmeteo_daily_rainfall.csv"
UPSTREAM_CSV = DAILY / "mahaweli_upstream_discharge.csv"
MANAMPITIYA = (7.9108, 81.0850)  # Mahaweli, upstream of the Trincomalee / Batticaloa flood plain
SEED = 42
LOOKBACK = 30
CLASSES = ["Low", "Medium", "High"]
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


def upstream() -> pd.DataFrame:
    """Modelled (GloFAS) Mahaweli discharge at Manampitiya (cached)."""
    if not UPSTREAM_CSV.exists():
        frame = glofas_daily(*MANAMPITIYA, date(2015, 1, 1), date.today() - timedelta(days=1))
        frame.to_csv(UPSTREAM_CSV, index=False)
    frame = pd.read_csv(UPSTREAM_CSV, parse_dates=["date"])
    return frame.rename(columns={"discharge_m3s": "upstream_m3s"})[["date", "upstream_m3s"]]


def sequences() -> tuple[np.ndarray, pd.DataFrame]:
    """Per town and day t: rain, local and Mahaweli discharge for days t-30 .. t-1."""
    flow = pd.read_csv(DAILY / "glofas_daily_discharge.csv", parse_dates=["date"])
    df = rainfall().merge(flow[["site", "date", "discharge_m3s"]], on=["site", "date"])
    df = df.merge(upstream(), on="date")
    seqs, keys = [], []
    for site, g in df.groupby("site"):
        g = g.set_index("date")[["rainfall_mm", "discharge_m3s", "upstream_m3s"]].asfreq("D")
        raw = g.to_numpy()
        x = np.log1p(raw)
        for i in range(LOOKBACK, len(g) + 1):
            if not np.isnan(x[i - LOOKBACK:i]).any():
                day = g.index[i - 1] + pd.Timedelta(days=1)
                seqs.append(x[i - LOOKBACK:i])
                rain = raw[i - LOOKBACK:i, 0]
                keys.append((site, day, rain[-1], rain[-3:].sum(), rain[-7:].sum(), rain.sum(), raw[i - 1, 1], raw[i - 1, 2]))
    cols = ["town", "date", "rain_1d", "rain_3d", "rain_7d", "rain_30d", "discharge", "upstream"]
    keys = pd.DataFrame(keys, columns=cols)
    keys["seq"] = np.arange(len(keys))
    return np.stack(seqs).astype("float32"), keys


def factors() -> pd.DataFrame:
    """The 35 factors averaged over each GN division's cells (most common value for classes)."""
    cells = pd.read_parquet(REAL / "eastern_sl_real_cells.parquet")
    numeric = [c for c in cells.columns if c not in NOT_FACTORS | set(CATEGORICAL)]
    g = cells.groupby("gn_id")
    out = g[numeric].mean()
    for c in CATEGORICAL:
        out[c] = g[c].agg(lambda s: s.mode().iloc[0])
    out["ds"] = g["adm3_name"].first()
    out["latitude"], out["longitude"] = g["latitude"].mean(), g["longitude"].mean()
    return out


def load_rows(place: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    obs = pd.read_csv(REAL / "gfm_gn_observations.csv", parse_dates=["date"])
    visible = obs.groupby("gn_id")["observed_cells"].transform("max")
    obs = obs[(visible >= 20) & (obs["observed_cells"] >= 0.5 * visible) & obs["gn_id"].isin(place.index)].copy()
    obs["severity"] = np.digitize(obs["flooded_cells"] / obs["observed_cells"], [0.05, 0.25])
    obs = obs.sort_values(["gn_id", "date"])
    # flood history uses strictly earlier dates only, otherwise the answer leaks into the input
    flooded = (obs["severity"] > 0).astype(int)
    before = obs.groupby("gn_id").cumcount()
    obs["past_flood_rate"] = (flooded.groupby(obs["gn_id"]).cumsum() - flooded) / before.clip(lower=1)

    sites = towns()
    pos = np.array([[t["latitude"], t["longitude"]] for t in sites])
    d = ((place[["latitude", "longitude"]].to_numpy()[:, None, :] - pos[None]) ** 2).sum(-1)
    nearest = pd.Series([sites[i]["site"] for i in d.argmin(1)], index=place.index)
    obs["town"] = obs["gn_id"].map(nearest)
    doy = obs["date"].dt.dayofyear * 2 * np.pi / 365.25
    obs["season_sin"], obs["season_cos"] = np.sin(doy), np.cos(doy)
    return obs.merge(keys, on=["town", "date"]).reset_index(drop=True)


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


def main() -> None:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    seqs, keys = sequences()
    place = factors()
    rows = load_rows(place, keys)

    table = pd.get_dummies(place.drop(columns=["ds", "latitude", "longitude"]), columns=CATEGORICAL, dtype=float)
    static = rows[["gn_id"]].join(table, on="gn_id").drop(columns="gn_id")
    static = static.join(rows[["past_flood_rate"]])
    moving = rows[["rain_1d", "rain_3d", "rain_7d", "rain_30d", "discharge", "upstream", "season_sin", "season_cos"]]

    groups = place["ds"]
    _, held = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(place, groups=groups))
    unseen = rows["gn_id"].isin(place.index[held]).to_numpy()
    year = rows["date"].dt.year.to_numpy()
    tr = np.flatnonzero((year <= 2021) & ~unseen)
    va = np.flatnonzero((year >= 2022) & (year <= 2023) & ~unseen)
    te = np.flatnonzero(year >= 2024)
    y = rows["severity"].to_numpy()

    def scaled(frame):
        frame = frame.fillna(frame.iloc[tr].median()).fillna(0)
        return StandardScaler().fit(frame.iloc[tr]).transform(frame).astype("float32")

    mean, std = seqs[rows["seq"].iloc[tr]].reshape(-1, 3).mean(0), seqs[rows["seq"].iloc[tr]].reshape(-1, 3).std(0)
    X_seq = ((seqs[rows["seq"]] - mean) / std).astype("float32")
    X_place = scaled(static.join(moving[["season_sin", "season_cos"]]))
    X_flat = scaled(static.join(moving))

    probs = {}
    weight = np.sqrt(len(tr) / (3 * np.bincount(y[tr], minlength=3)))[y[tr]]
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

    print("training two-branch hybrid", flush=True)
    hybrid = two_branch(X_place.shape[1])
    train_keras(hybrid, [X_seq, X_place], y, tr, va)
    probs["Hybrid: two-branch deep network"] = hybrid.predict([X_seq, X_place], batch_size=8192, verbose=0)

    test_unseen = te[unseen[te]]
    results = {name: {"test_2024_on": score(y[te], p[te]), "unseen_places_2024_on": score(y[test_unseen], p[test_unseen])}
               for name, p in probs.items()}

    # the flood under way while this was written; none of these dates was used in training
    dec = np.flatnonzero((rows["date"] >= "2026-12-01").to_numpy())
    wet = y[dec] > 0
    december = {"dates": sorted({str(d.date()) for d in rows["date"].iloc[dec]}), "gn_date_rows": len(dec),
                "rows_seen_flooded": int(wet.sum()), "models": {}}
    for name, p in probs.items():
        said = p[dec].argmax(1) > 0
        december["models"][name] = {"flooded_found": int((said & wet).sum()), "flooded_missed": int((~said & wet).sum()),
                                    "false_alarms": int((said & ~wet).sum()),
                                    "f1_macro": round(float(f1_score(y[dec], p[dec].argmax(1), average="macro")), 4)}

    # which inputs matter to the two-branch model: shuffle one group at a time on the test rows
    sample = np.random.default_rng(SEED).choice(te, size=min(20000, len(te)), replace=False)
    macro = lambda s, p: f1_score(y[sample], hybrid.predict([s, p], batch_size=8192, verbose=0).argmax(1),
                                  average="macro")
    base = macro(X_seq[sample], X_place[sample])
    order = np.random.default_rng(SEED).permutation(len(sample))
    importance = {"weather sequence (rain, river)": base - macro(X_seq[sample][order], X_place[sample])}
    names = list(static.columns) + ["season_sin", "season_cos"]
    for i, name in enumerate(names):
        shuffled = X_place[sample].copy()
        shuffled[:, i] = shuffled[order, i]
        importance[name] = base - macro(X_seq[sample], shuffled)

    out = {
        "status": "hybrid spatial-temporal severity on real satellite flood dates",
        "classes": "share of observed GN land flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %",
        "data_through": str(rows["date"].max().date()),
        "factors": [c for c in place.columns if c not in ("ds", "latitude", "longitude")],
        "rows": {"train (<=2021)": len(tr), "validation (2022-2023)": len(va), "test (2024 on)": len(te),
                 "test, unseen places": len(test_unseen)},
        "test_class_counts": {c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)},
        "results": results,
        "december_2026": december,
        "two_branch_permutation_importance": {k: round(float(v), 4) for k, v in
                                              sorted(importance.items(), key=lambda kv: -kv[1])},
        "limitations": [
            "GN divisions on the same date share the weather, so rows are not independent.",
            "Rainfall and discharge come from the nearest of six towns; discharge is modelled, not gauged.",
            "Flooding that drains between satellite passes is missed.",
            "Static land factors are current maps, applied to all years.",
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    table = pd.DataFrame([{"model": n, "test_set": s, **{k: r[k] for k in (
        "accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood", "flood_pr_auc", "brier_multiclass")}}
        for n, both in results.items() for s, r in both.items()])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    hybrid.save(OUT / "two_branch.keras")
    joblib.dump({"sequence_mean": mean, "sequence_std": std, "place_columns": names}, OUT / "scaling.joblib")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
