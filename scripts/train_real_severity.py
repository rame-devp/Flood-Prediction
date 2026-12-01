"""Severity classification on the fully REAL dataset (data/real/).

Labels: Copernicus GFM Sentinel-1 flood observations 2015-2026 (Low / Medium / High,
see scripts/real_data/s07_assemble.py). Factors: Copernicus DEM, ESA WorldCover,
WorldPop, SoilGrids, CHIRPS, Sentinel-2, OpenStreetMap. No synthetic rows.

Models: Logistic Regression, Random Forest, LightGBM, XGBoost, ANN (Keras).
Validation is spatial, because neighbouring 100 m cells are nearly identical:
  * test set = 30 % of 10 km blocks, never seen in training
  * 5-fold GroupKFold over 10 km blocks for the grid search
  * leave-one-district-out (train on 2 districts, test on the 3rd)
SHAP (LightGBM) explains the drivers. The best model is then applied to every
cell to make the susceptibility map used by the website.

Usage:  .venv\\Scripts\\python.exe scripts\\train_real_severity.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import evaluation  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
DATA = ROOT / "data" / "real"
OUT = ROOT / "experiments" / "real_severity"
SEED = 42
CLASSES = ["Low", "Medium", "High"]
CATEGORICAL = ["landcover_class", "soil_wrb_class"]
# Never inputs: labels, their sources, ids/coordinates, and WorldCover water (could echo a flood in 2021 imagery).
NOT_FEATURES = {"cell_row", "cell_col", "latitude", "longitude", "district", "gn_id", "gfm_observations",
                "flood_days", "ever_flooded", "severity", "block_10km", "adm4_name", "adm4_pcode",
                "adm3_name", "adm3_pcode", "water_pct"}


def prep(numeric, scale):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ])


def specs(numeric):
    return {
        "Logistic Regression": (Pipeline([("prep", prep(numeric, True)), ("model", LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=SEED))]), {"model__C": [0.1, 1.0]}, False),
        "Random Forest": (Pipeline([("prep", prep(numeric, False)), ("model", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1))]),
            {"model__max_depth": [12, None], "model__min_samples_leaf": [5]}, False),
        "LightGBM": (Pipeline([("prep", prep(numeric, False)), ("model", LGBMClassifier(
            n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=SEED,
            n_jobs=-1, verbosity=-1))]), {"model__max_depth": [6, -1], "model__num_leaves": [31, 63]}, False),
        "XGBoost": (Pipeline([("prep", prep(numeric, False)), ("model", XGBClassifier(
            n_estimators=300, learning_rate=0.05, objective="multi:softprob", eval_metric="mlogloss",
            random_state=SEED, n_jobs=-1))]), {"model__max_depth": [4, 6]}, True),
    }


class KerasANN:
    def __init__(self, numeric):
        self.prep = prep(numeric, True)

    def fit(self, X, y):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(SEED)
        m = self.prep.fit_transform(X)
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(m.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(3, activation="softmax")])
        self.model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        w = compute_class_weight("balanced", classes=np.arange(3), y=y)
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        h = self.model.fit(m, y, validation_split=0.2, epochs=200, batch_size=256,
                           class_weight=dict(enumerate(w)), callbacks=[stop], verbose=0)
        self.epochs = len(h.history["loss"])
        return self

    def predict_proba(self, X):
        return self.model.predict(self.prep.transform(X), verbose=0, batch_size=4096)


def fit(pipe, X, y, weighted):
    return pipe.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y)) if weighted else pipe.fit(X, y)


def shap_rank(pipe, X, numeric):
    import shap

    p, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    m = p.transform(X)
    names = [n.split("__", 1)[1] for n in p.get_feature_names_out()]
    v = shap.TreeExplainer(model).shap_values(m)
    v = np.stack(v, -1) if isinstance(v, list) else np.asarray(v)
    imp = np.abs(v).mean(axis=(0, 2))
    agg = {}
    for col, val in zip(names, imp):
        src = next((c for c in CATEGORICAL if col.startswith(c + "_")), col)
        agg[src] = agg.get(src, 0.0) + float(val)
    rank = sorted(agg.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh([r[0] for r in rank][::-1], [r[1] for r in rank][::-1], color="#2f6f9f")
    ax.set_xlabel("Mean |SHAP| (all classes)")
    ax.set_title("LightGBM flood severity drivers - REAL data (GFM 2015-2026)")
    fig.tight_layout(); fig.savefig(OUT / "shap_importance.png", dpi=150); plt.close(fig)
    return [{"feature": f, "mean_abs_shap": round(s, 4)} for f, s in rank]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "eastern_sl_real_training.csv", low_memory=False)
    df["soil_wrb_class"] = df["soil_wrb_class"].astype(str)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    numeric = [c for c in features if c not in CATEGORICAL]
    X, y = df[features], df["severity"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = df["block_10km"].to_numpy()
    print(f"{len(df):,} rows, {len(features)} factors, classes {dict(zip(CLASSES, np.bincount(y)))}")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED).split(X, y, groups))
    cv = GroupKFold(n_splits=5)
    fitted, weighted, cvres, results, probs = {}, {}, {}, {}, {}
    for name, (pipe, grid, w) in specs(numeric).items():
        print("grid search:", name, flush=True)
        kw = {"model__sample_weight": compute_sample_weight("balanced", y[tr])} if w else {}
        s = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1).fit(X.iloc[tr], y[tr], groups=groups[tr], **kw)
        fitted[name], weighted[name] = s.best_estimator_, w
        cvres[name] = {"best_params": {k.replace("model__", ""): v for k, v in s.best_params_.items()},
                       "cv_f1_macro_spatial": round(float(s.best_score_), 4)}
        probs[name] = s.best_estimator_.predict_proba(X.iloc[te])
        results[name] = evaluation.classification_metrics(y[te], probs[name], CLASSES)
    print("ANN", flush=True)
    ann = KerasANN(numeric).fit(X.iloc[tr], y[tr])
    probs["ANN"] = ann.predict_proba(X.iloc[te])
    results["ANN"] = evaluation.classification_metrics(y[te], probs["ANN"], CLASSES)

    print("leave-one-district-out", flush=True)
    lodo = {}
    for d in sorted(df["district"].unique()):
        m = (df["district"] != d).to_numpy()
        lodo[d] = {}
        for name in fitted:
            est = fit(clone(fitted[name]), X[m], y[m], weighted[name])
            r = evaluation.classification_metrics(y[~m], est.predict_proba(X[~m]), CLASSES)
            lodo[d][name] = {k: r[k] for k in ("accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood")}

    best = max(results, key=lambda n: results[n]["f1_macro"])
    tree_best = max((n for n in fitted if n != "Logistic Regression"), key=lambda n: results[n]["f1_macro"])
    print("SHAP", flush=True)
    sample = X.iloc[te].sample(min(3000, len(te)), random_state=SEED)
    shap_ranking = shap_rank(fitted["LightGBM"], sample, numeric)

    # Susceptibility map: best tree model on every cell.
    cells = pd.read_parquet(DATA / "eastern_sl_real_cells.parquet")
    cells["soil_wrb_class"] = cells["soil_wrb_class"].astype(str)
    p = fitted[tree_best].predict_proba(cells[features])
    cells["p_low"], cells["p_medium"], cells["p_high"] = p[:, 0], p[:, 1], p[:, 2]
    cells["predicted"] = np.array(CLASSES)[p.argmax(1)]
    cells[["cell_row", "cell_col", "latitude", "longitude", "district", "gn_id", "severity", "flood_days",
           "p_low", "p_medium", "p_high", "predicted"]].to_parquet(OUT / "cell_predictions.parquet", index=False)
    gn = cells.groupby(["gn_id", "adm4_name", "adm4_pcode", "adm3_name", "district"]).agg(
        observed_flooded_share=("severity", lambda s: (s != "Low").mean()),
        observed_high_share=("severity", lambda s: (s == "High").mean()),
        predicted_flood_prob=("p_low", lambda s: 1 - s.mean()),
        predicted_high_prob=("p_high", "mean")).reset_index()
    gn.to_csv(OUT / "gn_susceptibility.csv", index=False)

    comp = pd.DataFrame([{"model": n, **{k: r[k] for k in ("accuracy", "f1_macro", "precision_macro", "recall_macro",
                          "kappa", "auc_ovr_macro", "csi_flood", "brier_multiclass", "expected_calibration_error")}}
                         for n, r in results.items()])
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    joblib.dump({"models": fitted, "features": features, "categorical": CATEGORICAL, "class_names": CLASSES,
                 "best_tree_model": tree_best, "synthetic_labels": False}, OUT / "models.joblib")
    summary = json.loads((DATA / "dataset_summary.json").read_text())
    out = {
        "status": "three-class flood severity on REAL data (no synthetic rows)",
        "data": {**summary, "training_csv": "data/real/eastern_sl_real_training.csv",
                 "label_source": "Copernicus GFM (Sentinel-1) observed flood extent, 2015-2026",
                 "features": features, "excluded_from_features": sorted(NOT_FEATURES)},
        "validation": {"test": "30 % of 10 km spatial blocks held out", "cv": "5-fold GroupKFold on 10 km blocks",
                       "train_rows": int(len(tr)), "test_rows": int(len(te))},
        "cross_validation": cvres, "ann": {"architecture": "inputs -> 64 -> 32 -> 16 -> 3", "epochs": ann.epochs},
        "test_results": results, "best_model_by_macro_f1": best, "map_model": tree_best,
        "leave_one_district_out": lodo, "shap_lightgbm": shap_ranking,
        "limitations": [
            "Labels are satellite-observed flooding: Sentinel-1 passes every 6-12 days, so short floods between passes are missed.",
            "GFM cannot map water under dense forest, in dense built-up areas or in radar shadow (exclusion mask); such cells are not labelled flooded.",
            "Copernicus DEM is a surface model (trees/buildings included).",
            "Severity is flood frequency (how often a place floods), not water depth or damage.",
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(comp.to_string(index=False))
    print(f"best by macro-F1: {best}; map model: {tree_best}")


if __name__ == "__main__":
    main()
