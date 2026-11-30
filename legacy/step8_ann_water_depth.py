from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATASET_PATH = Path(__file__).with_name("eastern_sl_severity_data.csv")
DEPTH_CANDIDATES = ["water_depth_m", "water_depth_cm", "water_depth", "depth_m", "depth_cm"]
FEATURE_COLUMNS = [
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


def main():
    data = pd.read_csv(DATASET_PATH)
    depth_columns = [column for column in DEPTH_CANDIDATES if column in data.columns]

    print("STEP 8: ANN WATER-DEPTH MODEL")
    print("=" * 80)

    if not depth_columns:
        print("BLOCKED: no measured water-depth column is available.")
        print("The requested ANN output is continuous water depth, but this dataset")
        print("contains inundation_area_sqm, which is area and cannot be used as depth.")
        print("Add one of these columns before training:")
        print("  " + ", ".join(DEPTH_CANDIDATES))
        return

    try:
        import tensorflow as tf
    except ImportError:
        print("BLOCKED: TensorFlow is not installed in the active Python environment.")
        print("Install it with: python -m pip install tensorflow")
        return

    depth_column = depth_columns[0]
    features = data[FEATURE_COLUMNS].fillna(0)
    target = data[depth_column].astype(float)
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=42,
    )

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(train_features.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
    )
    model.fit(
        train_features,
        train_target,
        validation_split=0.2,
        epochs=200,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1,
    )

    predictions = model.predict(test_features, verbose=0).ravel()
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = mean_squared_error(test_target, predictions) ** 0.5
    mae = mean_absolute_error(test_target, predictions)
    r2 = r2_score(test_target, predictions)
    print(f"Depth target: {depth_column}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R²:   {r2:.4f}")


if __name__ == "__main__":
    main()