from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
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


DATASET_PATH = Path(__file__).with_name("eastern_sl_flood_data.csv")
TARGET_COLUMN = "flood_occurrence_current_event"
FEATURE_COLUMNS = [
    "elevation_m",
    "distance_to_river_m",
    "landcover",
    "soil_type",
    "population_density_per_km2",
    "built_up_percent",
    "rainfall_7d_mm",
    "monthly_rainfall_mm",
    "drainage_index",
    "ndvi",
    "ndwi",
    "historical_flood_count",
]
CATEGORICAL_COLUMNS = ["landcover", "soil_type"]


def prepare_features(train_data, test_data):
    combined = pd.concat(
        [train_data[FEATURE_COLUMNS], test_data[FEATURE_COLUMNS]], axis=0
    )
    combined = pd.get_dummies(
        combined,
        columns=CATEGORICAL_COLUMNS,
        dummy_na=True,
        dtype=float,
    ).fillna(0)
    return combined.iloc[: len(train_data)], combined.iloc[len(train_data) :]


def main():
    data = pd.read_csv(DATASET_PATH)
    target = (data[TARGET_COLUMN] == "Yes").astype(int)
    train_data, test_data, train_target, test_target = train_test_split(
        data,
        target,
        test_size=0.30,
        random_state=42,
        stratify=target,
    )

    train_features, test_features = prepare_features(train_data, test_data)
    model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(train_features, train_target)

    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)[:, 1]

    accuracy = accuracy_score(test_target, predictions)
    precision = precision_score(test_target, predictions, zero_division=0)
    recall = recall_score(test_target, predictions, zero_division=0)
    f1 = f1_score(test_target, predictions, zero_division=0)
    auc = roc_auc_score(test_target, probabilities)
    kappa = cohen_kappa_score(test_target, predictions)

    print("EASTERN SRI LANKA BINARY FLOOD CLASSIFICATION")
    print("=" * 80)
    print(f"Training samples: {len(train_data):,}")
    print(f"Test samples:     {len(test_data):,}")
    print(f"Flooded test cases: {test_target.sum():,}")
    print("\nMODEL METRICS")
    print("-" * 80)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC:       {auc:.4f}")
    print(f"Kappa:     {kappa:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 80)
    print(
        classification_report(
            test_target,
            predictions,
            target_names=["No Flood", "Flood"],
            zero_division=0,
        )
    )

    print("KURUGAMA ET AL. (2024) COMPARISON")
    print("-" * 80)
    comparison = pd.DataFrame(
        {
            "Metric": ["F1-Score", "AUC", "Kappa"],
            "Eastern Sri Lanka": [f1, auc, kappa],
            "Kurugama et al. (2024)": [0.907, 0.970, 0.813],
        }
    )
    print(comparison.to_string(index=False, float_format="{:.4f}".format))

    confusion = confusion_matrix(test_target, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Flood", "Flood"],
        yticklabels=["No Flood", "Flood"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Eastern Sri Lanka Flood Confusion Matrix")
    plt.tight_layout()
    confusion_path = Path(__file__).with_name("step4_eastern_confusion_matrix.png")
    plt.savefig(confusion_path, dpi=150)
    plt.close()

    false_positive_rate, true_positive_rate, _ = roc_curve(
        test_target, probabilities
    )
    plt.figure(figsize=(7, 6))
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"LightGBM (AUC = {auc:.3f})",
    )
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Eastern Sri Lanka Flood ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = Path(__file__).with_name("step4_eastern_roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()

    print(f"\nConfusion matrix saved as: {confusion_path.name}")
    print(f"ROC curve saved as:        {roc_path.name}")


if __name__ == "__main__":
    main()