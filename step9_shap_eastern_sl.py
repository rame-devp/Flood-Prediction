from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd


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


def main():
    try:
        import shap
    except ImportError:
        print("BLOCKED: SHAP is not installed in the active environment.")
        print("Install it with: python -m pip install shap")
        return

    data = pd.read_csv(DATASET_PATH)
    target = (data[TARGET_COLUMN] == "Yes").astype(int)
    features = pd.get_dummies(
        data[FEATURE_COLUMNS],
        columns=CATEGORICAL_COLUMNS,
        dummy_na=True,
        dtype=float,
    ).fillna(0)

    model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(features, target)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(features)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif getattr(shap_values, "ndim", 0) == 3:
        shap_values = shap_values[:, :, 1]

    mean_abs_shap = pd.Series(
        abs(shap_values).mean(axis=0), index=features.columns
    ).sort_values(ascending=False)

    # Aggregate one-hot SHAP values so categorical variables are compared as
    # factors rather than as separate category columns.
    factor_importance = {}
    for feature in FEATURE_COLUMNS:
        matching_columns = [
            column
            for column in features.columns
            if column == feature or column.startswith(f"{feature}_")
        ]
        factor_importance[feature] = mean_abs_shap[matching_columns].sum()
    factor_importance = pd.Series(factor_importance).sort_values(ascending=False)

    print("EASTERN SRI LANKA SHAP EXPLAINABILITY")
    print("=" * 80)
    print("Target: current flood occurrence")
    print("\nTOP 5 EASTERN FLOODING FACTORS")
    print("-" * 80)
    print(factor_importance.head(5).to_string())

    print("\nCOMPARISON WITH KURUGAMA ET AL. (2024)")
    print("-" * 80)
    kurugama_factors = ["elevation_m", "tri (not available)", "rainfall", "distance_to_river_m"]
    print("Kurugama factors: Altitude, TRI, Rainfall, Distance to River")
    print("Eastern factors ranked by SHAP:")
    for rank, factor in enumerate(factor_importance.head(5).index, start=1):
        print(f"{rank}. {factor}")
    print("TRI cannot be compared because it is absent from this dataset.")

    shap.summary_plot(shap_values, features, show=False, max_display=15)
    plt.title("SHAP Summary: Eastern Sri Lanka Flood Occurrence")
    plt.tight_layout()
    output_path = Path(__file__).with_name("step9_eastern_shap_summary.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSHAP summary saved as: {output_path.name}")


if __name__ == "__main__":
    main()