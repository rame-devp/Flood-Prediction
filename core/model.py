"""Model layer for the FloodGuard research prototype.

Trains the LightGBM binary flood-occurrence classifier with the exact
settings of ``step4_binary_classification_eastern.py`` and keeps a
joblib artefact plus metrics.json for the website.

Settings (must match step4, random_state=42 everywhere):
    LGBMClassifier(n_estimators=250, learning_rate=0.05,
                   random_state=42, n_jobs=1)
    70/30 stratified split, get_dummies(dummy_na=True) on
    landcover + soil_type, fillna(0).

Reference metrics the brief asks us to reproduce (tolerance 0.02):
    Accuracy 0.929, Precision 0.679, Recall 0.434, F1 0.529,
    AUC 0.944, Kappa 0.493, confusion [[807,17],[47,36]]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - exercised only in broken envs
    lgb = None

from core import data as data_layer

ARTIFACTS_DIR = data_layer.PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

REFERENCE_METRICS = {
    "accuracy": 0.929,
    "precision": 0.679,
    "recall": 0.434,
    "f1": 0.529,
    "auc": 0.944,
    "kappa": 0.493,
    "confusion_matrix": [[807, 17], [47, 36]],
    "source": "brief reference run of step4 settings (random_state=42)",
}

# Kurugama et al. (2024) - a DIFFERENT region and task. Shown neutrally.
KURUGAMA_REFERENCE = {
    "f1": 0.907,
    "auc": 0.970,
    "kappa": 0.813,
    "note": (
        "Kurugama et al. (2024) report different values on a different "
        "region and task. Datasets are not directly comparable; no claim "
        "is made that our model performs better."
    ),
}

TOLERANCE = 0.02


def _lgbm(balanced: bool = False):
    if lgb is None:
        raise RuntimeError(
            "lightgbm is not installed. Run: .venv\\Scripts\\python.exe "
            "-m pip install -r requirements.txt"
        )
    return lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
        class_weight="balanced" if balanced else None,
    )


def encode(
    features: pd.DataFrame, template_columns: pd.Index | None = None
) -> pd.DataFrame:
    """Select the rainfall-only features and fill missing values.

    The rainfall-only model uses two numeric inputs (rainfall_7d_mm and
    monthly_rainfall_mm); there are no categorical columns to one-hot encode.
    """
    encoded = features[data_layer.RAINFALL_FEATURES].copy()
    for col in data_layer.RAINFALL_FEATURES:
        encoded[col] = pd.to_numeric(encoded[col], errors="coerce")
    encoded = encoded.fillna(0)
    if template_columns is not None:
        encoded = _align_to(encoded, template_columns)
    return encoded


def _align_to(frame: pd.DataFrame, template_columns: pd.Index) -> pd.DataFrame:
    return frame.reindex(columns=template_columns, fill_value=0.0)


_KNOWN_CATEGORIES: dict[str, set[str]] | None = None


def known_categories() -> dict[str, set[str]]:
    """No categorical columns in the rainfall-only model."""
    return {}


def prepare_train_test(features_df: pd.DataFrame, target: pd.Series):
    """70/30 stratified split exactly as in step4."""
    train_data, test_data, train_target, test_target = train_test_split(
        features_df,
        target,
        test_size=0.30,
        random_state=42,
        stratify=target,
    )
    combined = pd.concat(
        [train_data[data_layer.RAINFALL_FEATURES], test_data[data_layer.RAINFALL_FEATURES]],
        axis=0,
    ).fillna(0)
    train_features = combined.iloc[: len(train_data)]
    test_features = combined.iloc[len(train_data) :]
    return train_data, test_data, train_features, test_features, train_target, test_target


def train(save: bool = True) -> dict[str, Any]:
    """Train the model and (optionally) persist model.joblib + metrics.json."""
    raw = data_layer.load_eastern_data()
    data_layer.verify_contract(raw)

    target = (raw[data_layer.TARGET_COLUMN] == "Yes").astype(int)
    _, _, train_features, test_features, train_target, test_target = prepare_train_test(
        raw, target
    )

    model = _lgbm()
    model.fit(train_features, train_target)

    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)[:, 1]

    metrics = compute_metrics(test_target.to_numpy(), predictions, probabilities)
    metrics["training_rows"] = int(len(train_features))
    metrics["test_rows"] = int(len(test_features))
    metrics["feature_columns"] = list(train_features.columns)
    metrics["model_inputs"] = list(data_layer.RAINFALL_FEATURES)
    metrics["leakage_excluded"] = list(data_layer.LEAKAGE_COLUMNS)
    metrics["random_state"] = 42
    metrics["hyperparameters"] = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "random_state": 42,
        "n_jobs": 1,
        "test_size": 0.30,
        "split": "stratified 70/30",
    }
    metrics["reference"] = REFERENCE_METRICS
    metrics["kurugama_2024"] = KURUGAMA_REFERENCE
    metrics["within_tolerance_of_reference"] = metrics_within_tolerance(metrics)
    metrics["recall_warning"] = (
        f"Recall is about {metrics['recall']:.2f}: many real flood cases "
        "are missed. This is a research prototype on synthetic labels, "
        "not an early-warning tool."
    )
    metrics["severity_note"] = (
        "Model inputs are rainfall only (rainfall_7d_mm, monthly_rainfall_mm). "
        "Severity is derived from inundation_area_sqm (Low < 100, Medium "
        "100-500, High > 500). In this dataset only Low (2,745) and High "
        "(277) rows exist - there are no Medium rows - so severity output "
        "can only be Low or High."
    )

    bundle = {
        "model": model,
        "feature_columns": list(train_features.columns),
        "model_inputs": list(data_layer.RAINFALL_FEATURES),
        "trained_on": "eastern_sl_flood_data.csv (synthetic, 3,022 rows)",
    }

    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {"bundle": bundle, "metrics": metrics}


def compute_metrics(y_true, predictions, probabilities) -> dict[str, Any]:
    """Standard binary metrics, same formulas as step4, plus CSI and per-class report."""
    cm = confusion_matrix(y_true, predictions)
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    # Keep the curve compact but faithful (at most 101 plotted points).
    stride = max(1, len(fpr) // 100)

    # CSI Calculation: Hits / (Hits + Misses + False Alarms)
    hits = np.sum((y_true == 1) & (predictions == 1))
    misses = np.sum((y_true == 1) & (predictions == 0))
    false_alarms = np.sum((y_true == 0) & (predictions == 1))
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0

    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "csi": round(float(csi), 4),
        "auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, predictions)), 4),
        "per_class": classification_report(y_true, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": [round(float(v), 5) for v in fpr[::stride]],
            "tpr": [round(float(v), 5) for v in tpr[::stride]],
        },
    }


def metrics_within_tolerance(metrics: dict) -> bool:
    """True when every headline metric is within 0.02 of the reference."""
    for key in ("accuracy", "precision", "recall", "f1", "auc", "kappa"):
        diff = abs(metrics[key] - REFERENCE_METRICS[key])
        if diff > TOLERANCE:
            return False
    return True


def load_bundle() -> dict[str, Any]:
    """Load model.joblib, training it first if the artefact is missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train(save=True)["bundle"]


def load_metrics() -> dict[str, Any]:
    """Read metrics.json, computing it first if missing."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return train(save=True)["metrics"]


def predict_one(inputs: dict[str, Any]) -> dict[str, Any]:
    """Predict flood probability for a single rainfall-only record.

    Handles:
      * missing values   -> fillna(0), same as training
      * out-of-range numbers -> passed through (LightGBM splits on them)

    Returns the probability, the 0/1 class, and an honest note about
    what the number does and does not mean.
    """
    bundle = load_bundle()
    model = bundle["model"]
    template_columns = pd.Index(bundle["feature_columns"])

    row: dict[str, Any] = {}
    for col in data_layer.RAINFALL_FEATURES:
        value = inputs.get(col, None)
        row[col] = np.nan if value is None else float(value)
    frame = pd.DataFrame([row])
    for col in data_layer.RAINFALL_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    encoded = frame.fillna(0)
    aligned = _align_to(encoded, template_columns)

    probability = float(model.predict_proba(aligned)[0, 1])
    predicted_class = int(probability >= 0.5)

    missing = [col for col in data_layer.RAINFALL_FEATURES if inputs.get(col) is None]

    return {
        "probability": round(probability, 4),
        "predicted_class": "Yes" if predicted_class else "No",
        "predicted_label": "Flood likely" if predicted_class else "Flood unlikely",
        "threshold": 0.5,
        "unseen_categories": [],
        "missing_inputs": missing,
        "recall_warning": (
            f"Model recall is about {load_metrics().get('recall', 0.43):.2f}: "
            "many real flood cases are missed. Rainfall-only model on "
            "synthetic labels; not an early-warning tool."
        ),
        "inputs_used": {
            col: (None if inputs.get(col) is None else float(inputs.get(col)))
            for col in data_layer.RAINFALL_FEATURES
        },
    }


def evaluate_spatial_generalization(df: pd.DataFrame) -> dict[str, Any]:
    """Test transferability by training on two districts and testing on the third.

    For each district in Eastern SL:
        1. Hold out that district.
        2. Train on others.
        3. Test on held-out.
    """
    districts = ["Ampara", "Batticaloa", "Trincomalee"]
    results = {}

    # Map target once
    target = (df[data_layer.TARGET_COLUMN] == "Yes").astype(int)

    for d_out in districts:
        # Split
        train_mask = df["district"] != d_out
        test_mask = df["district"] == d_out

        train_df = df[train_mask]
        test_df = df[test_mask]
        train_y = target[train_mask]
        test_y = target[test_mask]

        # Encode and train
        train_feat = encode(train_df)
        test_feat = encode(test_df, template_columns=train_feat.columns)

        model = _lgbm()
        model.fit(train_feat, train_y)

        preds = model.predict(test_feat)
        probs = model.predict_proba(test_feat)[:, 1]

        results[d_out] = {
            "f1": float(f1_score(test_y, preds, zero_division=0)),
            "auc": float(roc_auc_score(test_y, probs)),
        }

    avg_f1 = np.mean([r["f1"] for r in results.values()])
    avg_auc = np.mean([r["auc"] for r in results.values()])

    return {
        "per_district": results,
        "avg_f1": round(float(avg_f1), 4),
        "avg_auc": round(float(avg_auc), 4),
    }


def feature_importance() -> dict[str, Any]:
    """LightGBM split importance for the rainfall-only inputs."""
    bundle = load_bundle()
    model = bundle["model"]
    columns = bundle["feature_columns"]
    importances = model.feature_importances_
    per_column = {col: float(imp) for col, imp in zip(columns, importances)}

    aggregated: dict[str, float] = {col: 0.0 for col in data_layer.RAINFALL_FEATURES}
    for col, imp in per_column.items():
        matched = next(
            (f for f in data_layer.RAINFALL_FEATURES if col == f or col.startswith(f"{f}_")),
            None,
        )
        if matched:
            aggregated[matched] += imp

    total = sum(aggregated.values()) or 1.0
    ranked = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "importance_type": "LightGBM split count",
        "source": "artifacts/model.joblib (rainfall-only, trained on eastern_sl_flood_data.csv)",
        "factors": [
            {
                "feature": name,
                "importance": round(value, 2),
                "share": round(value / total, 4),
            }
            for name, value in ranked
        ],
        "per_encoded_column": per_column,
    }


def severity_model_note() -> dict[str, Any]:
    """Honest description of what severity output the site may show."""
    counts = data_layer.severity_summary()
    return {
        "rule": data_layer.SEVERITY_BINS,
        "counts": counts,
        "classes_available": ["Low", "High"],
        "medium_rows": counts["Medium"],
        "note": (
            "There are no Medium rows in this dataset, so any severity "
            "output can only be Low or High. Medium is explained as a rule "
            "but the model cannot emit it."
        ),
        "source": "eastern_sl_severity_data.csv (step5 derived from inundation_area_sqm)",
    }


if __name__ == "__main__":  # pragma: no cover
    result = train(save=True)
    m = result["metrics"]
    print("MODEL TRAINED")
    print(f"Accuracy : {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall   : {m['recall']:.4f}")
    print(f"F1       : {m['f1']:.4f}")
    print(f"AUC      : {m['auc']:.4f}")
    print(f"Kappa    : {m['kappa']:.4f}")
    print(f"Confusion: {m['confusion_matrix']}")
    print(f"Within 0.02 of reference: {m['within_tolerance_of_reference']}")
    print(f"Saved: {MODEL_PATH}")
    print(f"Saved: {METRICS_PATH}")
