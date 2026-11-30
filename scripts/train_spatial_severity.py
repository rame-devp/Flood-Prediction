"""Spatial severity classification: proposal Phases 3, 6 and 7 (FR-05 to FR-08,
FR-11, FR-13 to FR-16).

Models (all on the 13 spatial predictors, 3 classes Low / Medium / High):
    * Logistic Regression          (simple interpretable baseline)
    * Random Forest                (baseline)
    * LightGBM                     (primary baseline, Table 6 settings in grid)
    * XGBoost                      (boosting baseline, Table 6 settings in grid)
    * ANN 13-64-32-16-3            (TensorFlow/Keras, ReLU + Softmax)

Method:
    * Stratified 70/30 train/test split, random_state 42 (Section 12.4)
    * 5-fold stratified CV grid search on the training set (Section 12.10)
    * Class imbalance handled with balanced class weights (Section 12.9)
    * VIF multicollinearity check (FR-06)
    * Metrics: Accuracy, macro F1/Precision/Recall, Kappa, AUC, CSI, Brier, ECE
    * Spatial hold-out: leave-one-district-out (FR-13)
    * Temporal hold-out: train on records dated before 2025, test on 2025 (FR-14)
    * SHAP (TreeExplainer on LightGBM) and partial-dependence plots (FR-15/16)

DATA WARNING: every row is synthetic, district labels do not match the row
coordinates, and ``generation_date`` is a generation date, not a flood-event
date. Results show the pipeline works; they are not real-world validation.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_spatial_severity.py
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
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import evaluation, severity

warnings.filterwarnings("ignore", category=UserWarning)

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "spatial_severity"
RANDOM_STATE = 42
CLASS_NAMES = severity.CLASS_NAMES
KURUGAMA_2024 = {"f1": 0.907, "auc": 0.970, "kappa": 0.813,
                 "note": "Binary susceptibility in Rathnapura on real data; not directly comparable."}


def preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), severity.SPATIAL_NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), severity.SPATIAL_CATEGORICAL),
    ])


def model_specs() -> dict[str, tuple[Pipeline, dict, bool]]:
    """name -> (pipeline, grid, needs_sample_weight)."""
    return {
        "Logistic Regression": (
            Pipeline([("prep", preprocessor(scale=True)),
                      ("model", LogisticRegression(max_iter=3000, class_weight="balanced",
                                                   random_state=RANDOM_STATE))]),
            {"model__C": [0.1, 1.0, 10.0]},
            False,
        ),
        "Random Forest": (
            Pipeline([("prep", preprocessor(scale=False)),
                      ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                       random_state=RANDOM_STATE, n_jobs=1))]),
            {"model__max_depth": [None, 10], "model__min_samples_leaf": [1, 5]},
            False,
        ),
        "LightGBM": (
            Pipeline([("prep", preprocessor(scale=False)),
                      ("model", LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                                               num_leaves=31, class_weight="balanced",
                                               random_state=RANDOM_STATE, n_jobs=1, verbosity=-1))]),
            {"model__max_depth": [4, 6], "model__num_leaves": [15, 31]},
            False,
        ),
        "XGBoost": (
            Pipeline([("prep", preprocessor(scale=False)),
                      ("model", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                                              min_child_weight=1, objective="multi:softprob",
                                              eval_metric="mlogloss", random_state=RANDOM_STATE,
                                              n_jobs=1))]),
            {"model__max_depth": [4, 6], "model__min_child_weight": [1, 5]},
            True,  # multi-class: balanced sample weights replace scale_pos_weight
        ),
    }


class KerasANN:
    """ANN 13-64-32-16-3 (13 predictor variables; categoricals one-hot encoded)."""

    def __init__(self, epochs: int = 200, patience: int = 20) -> None:
        self.epochs = epochs
        self.patience = patience
        self.prep = preprocessor(scale=True)
        self.model = None
        self.history: dict | None = None

    def _build(self, input_width: int):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(RANDOM_STATE)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_width,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(3, activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "KerasANN":
        import tensorflow as tf

        matrix = self.prep.fit_transform(X)
        weights = compute_class_weight("balanced", classes=np.arange(3), y=y)
        self.model = self._build(matrix.shape[1])
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                restore_best_weights=True)
        history = self.model.fit(matrix, y, validation_split=0.2, epochs=self.epochs, batch_size=32,
                                 class_weight=dict(enumerate(weights)), callbacks=[stop], verbose=0)
        self.history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.prep.transform(X), verbose=0)

    @property
    def input_width(self) -> int:
        return int(self.model.input_shape[-1])


def fit_pipeline(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, weighted: bool) -> Pipeline:
    if weighted:
        pipe.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def holdout_eval(estimators: dict, X: pd.DataFrame, y: np.ndarray, train_mask: np.ndarray,
                 weighted: dict[str, bool]) -> dict:
    results = {}
    for name, estimator in estimators.items():
        if name == "ANN":
            fitted = KerasANN().fit(X[train_mask], y[train_mask])
        else:
            fitted = fit_pipeline(clone(estimator), X[train_mask], y[train_mask], weighted[name])
        probabilities = fitted.predict_proba(X[~train_mask])
        metrics = evaluation.classification_metrics(y[~train_mask], probabilities, CLASS_NAMES)
        results[name] = {k: metrics[k] for k in ("accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood")}
    return results


def plot_confusions(results: dict, path: Path) -> None:
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, name in zip(axes, names):
        sns.heatmap(np.array(results[name]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False, ax=ax)
        ax.set_title(f"{name}\nmacro-F1 {results[name]['f1_macro']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Spatial severity models - held-out test (SYNTHETIC labels)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(y_true: np.ndarray, probabilities: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    flood = np.isin(y_true, [1, 2])
    edges = np.linspace(0, 1, 11)
    for name, probs in probabilities.items():
        p_flood = probs[:, 1] + probs[:, 2]
        centres, observed = [], []
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (p_flood >= low) & (p_flood < high)
            if mask.sum() >= 5:
                centres.append(p_flood[mask].mean())
                observed.append(flood[mask].mean())
        ax.plot(centres, observed, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.set_xlabel("Predicted probability of flood (Medium + High)")
    ax.set_ylabel("Observed flood fraction")
    ax.set_title("Calibration (SYNTHETIC labels)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def shap_and_pdp(pipe: Pipeline, X_test: pd.DataFrame, output_dir: Path) -> dict:
    import shap

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    matrix = prep.transform(X_test)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    values = shap.TreeExplainer(model).shap_values(matrix)
    values = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    # values: (rows, features, classes)
    mean_abs = np.abs(values).mean(axis=(0, 2))

    # Aggregate one-hot columns back to their source variable.
    def source(col: str) -> str:
        for cat in severity.SPATIAL_CATEGORICAL:
            if col.startswith(cat + "_"):
                return cat
        return col

    per_var: dict[str, float] = {}
    for col, value in zip(names, mean_abs):
        per_var[source(col)] = per_var.get(source(col), 0.0) + float(value)
    ranking = sorted(per_var.items(), key=lambda kv: kv[1], reverse=True)
    pd.DataFrame(ranking, columns=["feature", "mean_abs_shap"]).to_csv(output_dir / "shap_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    labels, scores = zip(*ranking)
    ax.barh(labels[::-1], scores[::-1], color="#2f6f9f")
    ax.set_xlabel("Mean |SHAP value| (all classes, log-odds)")
    ax.set_title("LightGBM spatial severity - SHAP importance\n(SYNTHETIC labels: not real flood drivers)")
    fig.tight_layout()
    fig.savefig(output_dir / "shap_importance.png", dpi=150)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(values[:, :, 2], matrix, feature_names=names, show=False, max_display=12)
    plt.title("SHAP values for the High class (SYNTHETIC labels)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_high_class_beeswarm.png", dpi=150)
    plt.close("all")

    pdp_features = ["rainfall_7d_mm", "monthly_rainfall_mm", "elevation_m", "distance_to_river_m"]
    fig, axes = plt.subplots(1, len(pdp_features), figsize=(4 * len(pdp_features), 3.6), sharey=True)
    pdp_rows = []
    for ax, feature in zip(axes, pdp_features):
        result = partial_dependence(pipe, X_test, [feature], kind="average", grid_resolution=30)
        grid = result["grid_values"][0]
        for class_index, class_name in enumerate(CLASS_NAMES):
            curve = result["average"][class_index]
            ax.plot(grid, curve, label=class_name)
            pdp_rows += [{"feature": feature, "value": float(g), "class": class_name, "probability": float(p)}
                         for g, p in zip(grid, curve)]
        ax.set_xlabel(feature)
    axes[0].set_ylabel("Predicted probability")
    axes[0].legend(fontsize=8)
    fig.suptitle("Partial dependence - LightGBM spatial severity (SYNTHETIC labels)")
    fig.tight_layout()
    fig.savefig(output_dir / "partial_dependence.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(pdp_rows).to_csv(output_dir / "partial_dependence.csv", index=False)
    return {"ranking": [{"feature": f, "mean_abs_shap": round(v, 4)} for f, v in ranking],
            "pdp_features": pdp_features}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, labels, cutoff = severity.load_labelled()
    X = frame[severity.SPATIAL_FEATURES].copy()
    X[severity.SPATIAL_NUMERIC] = X[severity.SPATIAL_NUMERIC].astype(float)
    y = labels.to_numpy()
    counts = {name: int((y == i).sum()) for i, name in enumerate(CLASS_NAMES)}
    print("Class counts:", counts, "cut-off sqm:", round(cutoff))

    vif = evaluation.variance_inflation_factors(frame[severity.SPATIAL_NUMERIC])
    vif.to_csv(OUTPUT_DIR / "vif.csv", index=False)

    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y,
                                           random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = X.iloc[idx_train], X.iloc[idx_test], y[idx_train], y[idx_test]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    fitted: dict[str, object] = {}
    weighted: dict[str, bool] = {}
    grid_results: dict[str, dict] = {}
    test_results: dict[str, dict] = {}
    test_probabilities: dict[str, np.ndarray] = {}

    for name, (pipe, grid, needs_weight) in model_specs().items():
        print(f"Grid search: {name}", flush=True)
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        fit_kwargs = {"model__sample_weight": compute_sample_weight("balanced", y_train)} if needs_weight else {}
        search.fit(X_train, y_train, **fit_kwargs)
        fitted[name] = search.best_estimator_
        weighted[name] = needs_weight
        grid_results[name] = {"best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                              "cv_f1_macro": round(float(search.best_score_), 4)}
        probabilities = search.best_estimator_.predict_proba(X_test)
        test_probabilities[name] = probabilities
        test_results[name] = evaluation.classification_metrics(y_test, probabilities, CLASS_NAMES)

    print("Training ANN 13-64-32-16-3", flush=True)
    ann = KerasANN().fit(X_train, y_train)
    test_probabilities["ANN"] = ann.predict_proba(X_test)
    test_results["ANN"] = evaluation.classification_metrics(y_test, test_probabilities["ANN"], CLASS_NAMES)
    ann_info = {"architecture": f"{len(severity.SPATIAL_FEATURES)} variables "
                                f"({ann.input_width} encoded inputs) -> 64 -> 32 -> 16 -> 3",
                "activations": "ReLU hidden, Softmax output", "optimizer": "Adam",
                "loss": "sparse categorical cross-entropy", "early_stopping_patience": 20,
                "batch_size": 32, "epochs_trained": len(ann.history["loss"])}

    print("Spatial hold-out (leave one district out)", flush=True)
    estimators = {**{k: model_specs()[k][0].set_params(**{f"model__{p}": v for p, v in grid_results[k]['best_params'].items()})
                     for k in fitted}, "ANN": None}
    spatial_holdout = {}
    for district in sorted(frame["district"].unique()):
        mask = (frame["district"] != district).to_numpy()
        spatial_holdout[district] = holdout_eval(estimators, X, y, mask, weighted)

    print("Temporal hold-out (before 2025 vs 2025)", flush=True)
    dates = pd.to_datetime(frame["generation_date"])
    temporal_mask = (dates < "2025-01-01").to_numpy()
    temporal_holdout = holdout_eval(estimators, X, y, temporal_mask, weighted)

    print("SHAP and partial dependence", flush=True)
    explain = shap_and_pdp(fitted["LightGBM"], X_test, OUTPUT_DIR)

    # Spatial scores for the hybrid model: out-of-fold on train, model output on test.
    oof = cross_val_predict(clone(fitted["LightGBM"]), X_train, y_train, cv=cv, method="predict_proba")
    scores = pd.DataFrame({
        "record_id": frame["record_id"].to_numpy(),
        "district": frame["district"].to_numpy(),
        "generation_date": frame["generation_date"].to_numpy(),
        "severity": y,
        "split": "train",
    })
    scores.loc[idx_test, "split"] = "test"
    for i, name in enumerate(CLASS_NAMES):
        scores[f"spatial_p_{name.lower()}"] = np.nan
        scores.loc[idx_train, f"spatial_p_{name.lower()}"] = oof[:, i]
        scores.loc[idx_test, f"spatial_p_{name.lower()}"] = test_probabilities["LightGBM"][:, i]
    scores.to_csv(OUTPUT_DIR / "spatial_scores.csv", index=False)

    comparison = pd.DataFrame([
        {"model": name, **{k: r[k] for k in ("accuracy", "f1_macro", "precision_macro", "recall_macro",
                                             "kappa", "auc_ovr_macro", "csi_flood",
                                             "brier_multiclass", "expected_calibration_error")}}
        for name, r in test_results.items()
    ])
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    plot_confusions(test_results, OUTPUT_DIR / "confusion_matrices.png")
    plot_calibration(y_test, test_probabilities, OUTPUT_DIR / "calibration.png")

    joblib.dump({"models": fitted, "features": severity.SPATIAL_FEATURES, "class_names": CLASS_NAMES,
                 "medium_high_cutoff_sqm": cutoff, "synthetic_labels": True}, OUTPUT_DIR / "models.joblib")
    ann.model.save(OUTPUT_DIR / "ann_13-64-32-16-3.keras")
    joblib.dump(ann.prep, OUTPUT_DIR / "ann_preprocessor.joblib")

    best = max(test_results, key=lambda n: test_results[n]["f1_macro"])
    result = {
        "status": "three-class spatial severity models on SYNTHETIC labels",
        "data": {"source": "eastern_sl_flood_data.csv", "rows": int(len(y)), "all_synthetic": True,
                 "class_counts": counts, "thresholds": severity.threshold_description(cutoff),
                 "medium_high_cutoff_sqm": round(cutoff, 1),
                 "threshold_note": "Proposal Table 4 cut-offs (100/500 sqm) give 0 Medium rows; reconciled per Table 4 note.",
                 "features": severity.SPATIAL_FEATURES,
                 "proposal_features_not_in_data": severity.PROPOSAL_FEATURES_NOT_IN_DATA,
                 "excluded_leakage": severity.LEAKAGE},
        "split": {"type": "stratified 70/30", "random_state": RANDOM_STATE,
                  "train_rows": int(len(idx_train)), "test_rows": int(len(idx_test))},
        "cross_validation": {"folds": 5, "scoring": "f1_macro", "results": grid_results},
        "class_imbalance": "balanced class weights (LR/RF/LightGBM/ANN) and balanced sample weights (XGBoost)",
        "ann": ann_info,
        "test_results": test_results,
        "best_model_by_macro_f1": best,
        "spatial_holdout_leave_one_district_out": spatial_holdout,
        "temporal_holdout_pre2025_vs_2025": temporal_holdout,
        "vif": vif.to_dict(orient="records"),
        "shap_lightgbm": explain,
        "kurugama_2024_reference": KURUGAMA_2024,
        "limitations": [
            "Every row is synthetic (is_synthetic == True); scores are not real-world performance.",
            "Row coordinates do not match their district labels, so the district hold-out tests label transfer, not geography.",
            "generation_date is when the synthetic row was generated, not a flood-event date.",
            "Slope, aspect, curvature, TRI, TWI, STI and distance from road are not in the dataset.",
            "Medium/High split is the median flooded area, reconciled from proposal Table 4.",
        ],
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"Best by macro-F1: {best}. Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
