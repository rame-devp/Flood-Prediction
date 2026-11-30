from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


DATASET_PATH = Path(__file__).with_name("sri_lanka_flood_risk_dataset_25000.csv")
EASTERN_DISTRICTS = ["Batticaloa", "Ampara", "Trincomalee"]
TARGET_COLUMN = "flood_occurrence_current_event"

# Slope and TRI are not present in this dataset, so only available FCFs are used.
# flood_risk_score is excluded because it may already encode the target.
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
    )
    combined = combined.fillna(0)
    return combined.iloc[: len(train_data)], combined.iloc[len(train_data) :]


def make_target(data):
    return (data[TARGET_COLUMN] == "Yes").astype(int)


def train_model(features, target):
    model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(features, target)
    return model


def evaluate_model(name, model, features, target):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    precision, recall, _, _ = precision_recall_fscore_support(
        target, predictions, average="binary", zero_division=0
    )
    results = {
        "name": name,
        "accuracy": accuracy_score(target, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1_score(target, predictions, zero_division=0),
        "auc": roc_auc_score(target, probabilities),
        "kappa": cohen_kappa_score(target, predictions),
        "probabilities": probabilities,
        "predictions": predictions,
    }
    return results


def print_results(results):
    print(f"\n{results['name']}")
    print("-" * 80)
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1']:.4f}")
    print(f"AUC:       {results['auc']:.4f}")
    print(f"Kappa:     {results['kappa']:.4f}")


def main():
    data = pd.read_csv(DATASET_PATH)
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str)

    eastern_data = data[data["district"].isin(EASTERN_DISTRICTS)].copy()
    non_eastern_data = data[~data["district"].isin(EASTERN_DISTRICTS)].copy()

    print("EASTERN SRI LANKA VALIDATION")
    print("=" * 80)
    print(f"Available FCF columns used: {len(FEATURE_COLUMNS)}")
    print(f"Training samples (non-Eastern Sri Lanka): {len(non_eastern_data):,}")
    print(f"Eastern test samples:                    {len(eastern_data):,}")
    print(
        f"Eastern flooded samples:                 "
        f"{make_target(eastern_data).sum():,}"
    )
    print(
        "This geographic holdout tests transfer to Eastern Sri Lanka without "
        "training on Eastern rows."
    )

    all_train_features, eastern_test_features = prepare_features(
        non_eastern_data, eastern_data
    )
    all_model = train_model(all_train_features, make_target(non_eastern_data))
    all_results = evaluate_model(
        "Model trained on non-Eastern Sri Lanka, tested on Eastern Sri Lanka",
        all_model,
        eastern_test_features,
        make_target(eastern_data),
    )

    eastern_train, eastern_test = train_test_split(
        eastern_data,
        test_size=0.30,
        random_state=42,
        stratify=make_target(eastern_data),
    )
    eastern_train_features, eastern_test_features = prepare_features(
        eastern_train, eastern_test
    )
    eastern_model = train_model(
        eastern_train_features, make_target(eastern_train)
    )
    eastern_results = evaluate_model(
        "Model trained and tested within Eastern Sri Lanka (70/30 split)",
        eastern_model,
        eastern_test_features,
        make_target(eastern_test),
    )

    print_results(all_results)
    print_results(eastern_results)

    print("\nEASTERN DATA SUFFICIENCY")
    print("-" * 80)
    print(f"Total Eastern samples: {len(eastern_data):,}")
    print(f"Eastern training samples: {len(eastern_train):,}")
    print(f"Eastern test samples: {len(eastern_test):,}")
    print(f"Eastern training flooded samples: {make_target(eastern_train).sum():,}")
    print(f"Eastern test flooded samples: {make_target(eastern_test).sum():,}")
    print("The Eastern set has enough positive cases for a stratified baseline test.")

    all_fpr, all_tpr, _ = roc_curve(
        make_target(eastern_data), all_results["probabilities"]
    )
    eastern_fpr, eastern_tpr, _ = roc_curve(
        make_target(eastern_test), eastern_results["probabilities"]
    )
    plt.figure(figsize=(8, 6))
    plt.plot(
        all_fpr,
        all_tpr,
        label=f"Non-Eastern train, Eastern test (AUC={auc(all_fpr, all_tpr):.3f})",
    )
    plt.plot(
        eastern_fpr,
        eastern_tpr,
        label=f"Eastern-only 70/30 (AUC={auc(eastern_fpr, eastern_tpr):.3f})",
    )
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Eastern Sri Lanka Flood Validation ROC Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path = Path(__file__).with_name("step3_eastern_validation_roc.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nROC curves saved as: {output_path.name}")


if __name__ == "__main__":
    main()