from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "eastern_sl_severity.csv"
MODEL_FILE = BASE_DIR / "backend" / "lgbm_model.pkl"
FEATURES = [
    "elevation_m",
    "distance_to_river_m",
    "rainfall_7d_mm",
    "ndvi",
]
TARGET = "severity"


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_FILE}. Run filter_data.py first."
        )

    df = pd.read_csv(DATA_FILE)
    required_columns = set(FEATURES) | {TARGET}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Training dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if df.empty:
        raise ValueError(f"Training dataset is empty: {DATA_FILE}")

    x_train = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y_train = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    if x_train.isna().any().any() or y_train.isna().any():
        raise ValueError("Training data contains missing feature or target values.")
    if not set(y_train.unique()).issubset({0, 1, 2}):
        raise ValueError("Severity values must be 0, 1, or 2.")
    if y_train.nunique() < 2:
        raise ValueError(
            "Training requires at least two severity classes; only one is present."
        )

    model = LGBMClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"Trained on {len(df):,} rows with features: {', '.join(FEATURES)}")
    print(f"Severity classes present: {sorted(y_train.unique().tolist())}")
    if 1 not in y_train.unique():
        print(
            "WARNING: No severity-1 examples are present. The model cannot learn "
            "to predict Medium severity until such examples exist in the dataset."
        )
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()
