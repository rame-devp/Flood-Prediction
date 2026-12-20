"""Hybrid spatial-temporal severity model on REAL flood dates (proposal Section 12.12).

One row = one GN division on one Sentinel-1 date. Class = share of its observed land
flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %.

  Spatial   LightGBM: how often a GN floods, from static factors only. Scores are
            out-of-fold (GN divisions grouped by DS division), labels from <= 2021.
  Temporal  Bi-LSTM: share of a town's GN divisions flooded on day t, from the 14 days
            of rainfall (CHIRPS) and river discharge (GloFAS, modelled) ENDING t-1.
  Hybrid    Logistic Regression stacking both scores and their interaction.

Time split: base models <= 2021, meta-model 2022-2023, test 2024-2026. The test years
are never used to fit or tune anything.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from core import evaluation  # noqa: E402

OUT = ROOT / "experiments" / "real_hybrid"
SEED = 42
LOOKBACK = 14
CLASSES = ["Low", "Medium", "High"]
# NDVI/NDWI are left out on purpose: a satellite image can see the water being predicted
STATIC = ["elevation_m", "slope_deg", "hand_m", "twi", "distance_to_drainage_m", "distance_to_river_m",
          "rain_mean_annual_mm", "rain_nem_mean_mm", "rain_p95_month_mm", "built_up_pct", "cropland_pct",
          "tree_pct", "wetland_pct", "clay_pct", "sand_pct", "population_density_per_km2",
          "distance_to_road_m"]


def load_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    prof = pd.read_csv(ROOT / "data" / "real" / "web" / "gn_profiles.csv")
    obs = pd.read_csv(ROOT / "data" / "real" / "gfm_gn_observations.csv", parse_dates=["date"])
    visible = obs.groupby("gn_id")["observed_cells"].transform("max")
    obs = obs[(visible >= 20) & (obs["observed_cells"] >= 0.5 * visible) & obs["gn_id"].isin(prof["gn_id"])].copy()
    obs["share"] = obs["flooded_cells"] / obs["observed_cells"]
    obs["severity"] = np.digitize(obs["share"], [0.05, 0.25])

    towns = yaml.safe_load((ROOT / "risk_config.yaml").read_text(encoding="utf-8"))["towns"]
    names = list(towns)
    pos = np.array([[towns[t]["latitude"], towns[t]["longitude"]] for t in names])
    d = ((prof[["latitude", "longitude"]].to_numpy()[:, None, :] - pos[None]) ** 2).sum(-1)
    prof["town"] = [names[i] for i in d.argmin(1)]
    return obs.merge(prof[["gn_id", "town"]], on="gn_id"), prof


def spatial_scores(rows: pd.DataFrame, prof: pd.DataFrame) -> pd.Series:
    """Out-of-fold flood frequency per GN, learnt from training years only."""
    target = (rows[rows["date"].dt.year <= 2021].assign(f=lambda r: (r["severity"] > 0).astype(float))
              .groupby("gn_id")["f"].mean())
    p = prof.set_index("gn_id")
    pred = pd.Series(np.nan, index=p.index)
    for tr, te in GroupKFold(n_splits=5).split(p, groups=p["ds_division"]):
        train = p.index[tr].intersection(target.index)
        model = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              random_state=SEED, verbosity=-1)
        model.fit(p.loc[train, STATIC], target.loc[train])
        pred.iloc[te] = model.predict(p.iloc[te][STATIC])
    return pred


def sequences() -> tuple[np.ndarray, pd.DataFrame]:
    """Per town and day t: rainfall and discharge for days t-14 .. t-1."""
    daily = ROOT / "data" / "daily"
    rain = pd.read_csv(daily / "chirps_daily_rainfall.csv", parse_dates=["date"])
    flow = pd.read_csv(daily / "glofas_daily_discharge.csv", parse_dates=["date"])
    df = rain[["site", "date", "rainfall_mm"]].merge(flow[["site", "date", "discharge_m3s"]], on=["site", "date"])
    seqs, keys = [], []
    for site, g in df.groupby("site"):
        g = g.set_index("date").asfreq("D")
        x = np.log1p(g[["rainfall_mm", "discharge_m3s"]].to_numpy())
        for i in range(LOOKBACK, len(g)):
            window = x[i - LOOKBACK:i]
            if not np.isnan(window).any():
                seqs.append(window)
                keys.append((site, g.index[i]))
    return np.stack(seqs).astype("float32"), pd.DataFrame(keys, columns=["town", "date"])


def temporal_scores(rows: pd.DataFrame) -> pd.DataFrame:
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    X, keys = sequences()
    share = rows.assign(f=(rows["severity"] > 0).astype(float)).groupby(["town", "date"])["f"].mean()
    y = keys.join(share, on=["town", "date"])["f"]
    year = keys["date"].dt.year
    train = (y.notna() & (year <= 2020)).to_numpy()
    val = (y.notna() & (year == 2021)).to_numpy()
    mean, std = X[train].reshape(-1, 2).mean(0), X[train].reshape(-1, 2).std(0)
    X = (X - mean) / std
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(LOOKBACK, 2)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    model.fit(X[train], y[train], validation_data=(X[val], y[val]), epochs=150, batch_size=32,
              callbacks=[stop], verbose=0)
    keys["temporal"] = model.predict(X, verbose=0, batch_size=4096)[:, 0]
    keys["rain_7d"] = np.expm1(X[:, -7:, 0] * std[0] + mean[0]).sum(1)
    return keys


def evaluate(rows: pd.DataFrame, cols: list[str]) -> tuple[dict, object]:
    year = rows["date"].dt.year
    fit, test = rows[(year >= 2022) & (year <= 2023)], rows[year >= 2024]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(fit[cols], fit["severity"])
    p = model.predict_proba(test[cols])
    res = evaluation.classification_metrics(test["severity"].to_numpy(), p, CLASSES)
    flooded = (test["severity"] > 0).to_numpy()
    res["flood_roc_auc"] = round(float(roc_auc_score(flooded, 1 - p[:, 0])), 4)
    res["flood_pr_auc"] = round(float(average_precision_score(flooded, 1 - p[:, 0])), 4)
    return res, model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, prof = load_rows()
    rows["spatial"] = rows["gn_id"].map(spatial_scores(rows, prof))
    rows = rows.merge(temporal_scores(rows), on=["town", "date"])
    rows["interaction"] = rows["spatial"] * rows["temporal"]

    variants = {
        "Rainfall only (last 7 days)": ["rain_7d"],
        "Spatial only (LightGBM)": ["spatial"],
        "Temporal only (Bi-LSTM)": ["temporal"],
        "Hybrid (stacked)": ["spatial", "temporal", "interaction"],
    }
    results, models = {}, {}
    for name, cols in variants.items():
        results[name], models[name] = evaluate(rows, cols)

    year = rows["date"].dt.year
    splits = {"base models (<=2021)": year <= 2021, "meta-model (2022-2023)": (year >= 2022) & (year <= 2023),
              "test (2024-2026)": year >= 2024}
    coef = models["Hybrid (stacked)"][-1].coef_
    out = {
        "status": "hybrid spatial-temporal severity on REAL satellite flood dates",
        "classes": "share of observed GN land flooded that day: Low < 5 %, Medium 5-25 %, High >= 25 %",
        "rows": {k: int(m.sum()) for k, m in splits.items()},
        "test_class_counts": {c: int(((rows["severity"] == i) & (year >= 2024)).sum()) for i, c in enumerate(CLASSES)},
        "test_results": results,
        "hybrid_coefficients": {c: dict(zip(variants["Hybrid (stacked)"], np.round(coef[i], 3).tolist()))
                                for i, c in enumerate(CLASSES)},
        "limitations": [
            "GN divisions on the same date share the weather, so rows are not independent.",
            "Rainfall and discharge come from the nearest of six towns; discharge is modelled, not gauged.",
            "Flooding that drains between satellite passes is missed.",
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame([{"model": n, **{k: r[k] for k in ("accuracy", "f1_macro", "kappa", "auc_ovr_macro",
                  "csi_flood", "flood_roc_auc", "flood_pr_auc", "brier_multiclass")}}
                  for n, r in results.items()]).to_csv(OUT / "model_comparison.csv", index=False)
    print(pd.read_csv(OUT / "model_comparison.csv").to_string(index=False))
    print(json.dumps(out["rows"]), json.dumps(out["test_class_counts"]))


if __name__ == "__main__":
    main()
