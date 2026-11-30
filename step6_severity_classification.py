"""Train an honest severity-classification prototype on available labels.

The current derived dataset contains only Low and High severity examples;
there are no Medium rows. All rows are marked synthetic. This script therefore
trains and reports a two-class prototype and explicitly records that a
three-class, real-world severity result has not been achieved.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "eastern_sl_severity_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "audit_output" / "severity_classification"
MODEL_PATH = OUTPUT_DIR / "severity_model.joblib"
METRICS_PATH = OUTPUT_DIR / "severity_metrics.json"
CONFUSION_PATH = OUTPUT_DIR / "severity_confusion_matrix.png"
IMPORTANCE_PATH = OUTPUT_DIR / "severity_feature_importance.png"
IMPORTANCE_CSV_PATH = OUTPUT_DIR / "severity_feature_importance.csv"
LEGACY_CONFUSION_PATH = PROJECT_ROOT / "step6_severity_confusion_matrix.png"
LEGACY_IMPORTANCE_PATH = PROJECT_ROOT / "step6_severity_feature_importance.png"

TARGET_COLUMN = "severity"
SEVERITY_ORDER = ["Low", "Medium", "High"]
POSITIVE_CLASS = "High"

NUMERIC_FEATURES = [
    "elevation_m",
    "distance_to_river_m",
    "population_density_per_km2",
    "built_up_percent",
    "rainfall_7d_mm",
    "monthly_rainfall_mm",
    "drainage_index",
    "ndvi",
    "ndwi",
    "historical_flood_count",
]
CATEGORICAL_FEATURES = ["landcover", "soil_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FORBIDDEN_FEATURES = {
    TARGET_COLUMN,
    "inundation_area_sqm",
    "flood_risk_score",
    "flood_occurrence_current_event",
}


def build_pipeline() -> Pipeline:
    """Build a training-only preprocessing and LightGBM classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    classifier = LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        class_weight="balanced",
        verbosity=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def train_and_evaluate() -> dict[str, Any]:
    data = pd.read_csv(DATASET_PATH)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Severity dataset is missing required columns: {missing}")
    overlap = FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS)
    if overlap:
        raise ValueError(f"Target/leakage columns cannot be model inputs: {sorted(overlap)}")

    if "is_synthetic" in data.columns and not data["is_synthetic"].eq(True).all():
        raise ValueError(
            "Expected the current all-synthetic dataset; inspect mixed provenance "
            "before running this experiment."
        )

    observed_classes = set(data[TARGET_COLUMN].dropna().unique())
    unknown_classes = observed_classes.difference(SEVERITY_ORDER)
    if unknown_classes:
        raise ValueError(f"Unexpected severity labels: {sorted(unknown_classes)}")

    present_classes = [label for label in SEVERITY_ORDER if label in observed_classes]
    absent_classes = [label for label in SEVERITY_ORDER if label not in observed_classes]
    if len(present_classes) != 2 or POSITIVE_CLASS not in present_classes:
        raise ValueError(
            "This prototype expects both Low and High labels. "
            f"Found present classes: {present_classes}"
        )

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=42,
        stratify=target,
    )

    model = build_pipeline()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    high_probability = model.predict_proba(x_test)[
        :, list(model.named_steps["classifier"].classes_).index(POSITIVE_CLASS)
    ]

    matrix = confusion_matrix(y_test, predictions, labels=present_classes)
    report = classification_report(
        y_test,
        predictions,
        labels=present_classes,
        target_names=present_classes,
        output_dict=True,
        zero_division=0,
    )
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "high_precision": float(
            precision_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "high_recall": float(
            recall_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "high_f1": float(
            f1_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0)
        ),
        "high_auc": float(
            roc_auc_score((y_test == POSITIVE_CLASS).astype(int), high_probability)
        ),
        "cohen_kappa": float(cohen_kappa_score(y_test, predictions, labels=present_classes)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "confusion_matrix_labels": present_classes,
        "classification_report": report,
    }

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.DataFrame(
        {"feature": feature_names, "gain_split_importance": classifier.feature_importances_}
    ).sort_values("gain_split_importance", ascending=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "status": "two_class_prototype_on_synthetic_labels",
        "target": TARGET_COLUMN,
        "classes_present": present_classes,
        "classes_absent": absent_classes,
        "class_counts": {
            label: int(data[TARGET_COLUMN].eq(label).sum()) for label in SEVERITY_ORDER
        },
        "synthetic_rows": bool(data["is_synthetic"].eq(True).all())
        if "is_synthetic" in data.columns
        else None,
        "source_rows": int(len(data)),
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "training_class_counts": {
            label: int(y_train.eq(label).sum()) for label in present_classes
        },
        "test_class_counts": {
            label: int(y_test.eq(label).sum()) for label in present_classes
        },
        "features": FEATURE_COLUMNS,
        "excluded_target_and_leakage_columns": sorted(FORBIDDEN_FEATURES),
        "split": "stratified random 70/30; random_state=42",
        "model": {
            "type": "LightGBM binary classifier",
            "n_estimators": 250,
            "learning_rate": 0.05,
            "class_weight": "balanced",
        },
        "metrics": metrics,
        "limitations": [
            "All supplied rows are marked synthetic; metrics are not real-event validation.",
            "No Medium examples exist, so this is not a three-class classifier.",
            "Severity target is derived from inundation_area_sqm, not verified observations.",
            "Random split does not establish temporal or geographic generalization.",
            "This model is an experiment and must not be used for emergency decisions.",
        ],
    }

    joblib.dump(
        {
            "pipeline": model,
            "classes": present_classes,
            "features": FEATURE_COLUMNS,
            "trained_on": "eastern_sl_severity_data.csv (all synthetic rows)",
            "status": metrics_payload["status"],
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    importances.to_csv(IMPORTANCE_CSV_PATH, index=False)

    confusion_frame = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in present_classes],
        columns=[f"Predicted {label}" for label in present_classes],
    )
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(confusion_frame, annot=True, fmt="d", cmap="YlOrRd")
    plt.title("Low/High Severity Prototype\nSynthetic labels only")
    plt.tight_layout()
    plt.savefig(CONFUSION_PATH, dpi=180)
    plt.close()
    shutil.copyfile(CONFUSION_PATH, LEGACY_CONFUSION_PATH)

    top_features = importances.head(12).sort_values("gain_split_importance")
    plt.figure(figsize=(9, 6))
    plt.barh(
        top_features["feature"].str.replace("numeric__", "", regex=False)
        .str.replace("categorical__landcover_", "landcover: ", regex=False)
        .str.replace("categorical__soil_type_", "soil: ", regex=False),
        top_features["gain_split_importance"],
        color="#117E85",
    )
    plt.xlabel("LightGBM split importance")
    plt.title("Severity Prototype Feature Importance\nSynthetic labels only")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_PATH, dpi=180)
    plt.close()
    shutil.copyfile(IMPORTANCE_PATH, LEGACY_IMPORTANCE_PATH)

    return {
        "payload": metrics_payload,
        "model_path": MODEL_PATH,
        "metrics_path": METRICS_PATH,
        "confusion_path": CONFUSION_PATH,
        "importance_path": IMPORTANCE_PATH,
        "importance_csv_path": IMPORTANCE_CSV_PATH,
    }


def main() -> None:
    result = train_and_evaluate()
    payload = result["payload"]
    metrics = payload["metrics"]
    print("EASTERN SRI LANKA SEVERITY CLASSIFICATION - PROTOTYPE")
    print("=" * 72)
    print("Target: Low vs High; all source records are synthetic.")
    print(f"Class counts: {payload['class_counts']}")
    print(f"Absent classes: {payload['classes_absent']}")
    print(
        f"Rows: {payload['source_rows']:,} total; "
        f"{payload['training_rows']:,} train; {payload['test_rows']:,} test"
    )
    print("\nTEST METRICS")
    for metric in (
        "accuracy",
        "high_precision",
        "high_recall",
        "high_f1",
        "high_auc",
        "cohen_kappa",
    ):
        print(f"{metric}: {metrics[metric]:.4f}")
    print("\nCONFUSION MATRIX — rows/columns: Low, High")
    print(pd.DataFrame(metrics["confusion_matrix"], index=payload["classes_present"],
                       columns=payload["classes_present"]).to_string())
    print("\nIMPORTANT LIMITATION")
    print("No Medium examples exist; this is not a three-class or real-world model.")
    print("\nSaved:")
    for key in ("model_path", "metrics_path", "confusion_path", "importance_path",
                "importance_csv_path"):
        print(f"- {result[key]}")


if __name__ == "__main__":
    main()
