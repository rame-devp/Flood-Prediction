from pathlib import Path

import pandas as pd


DATASET_PATH = Path(__file__).with_name("sri_lanka_flood_risk_dataset_25000.csv")


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)

    print("DATASET INFORMATION")
    print("=" * 80)
    print(f"File: {DATASET_PATH.name}")
    print(f"Shape: {data.shape[0]:,} rows x {data.shape[1]} columns")

    print("\n.INFO()")
    print("-" * 80)
    data.info()

    print("\n.DESCRIBE() - numeric columns")
    print("-" * 80)
    print(data.describe().transpose().to_string())

    print("\n.HEAD()")
    print("-" * 80)
    print(data.head().to_string())

    print("\nCOLUMN NAMES")
    print("-" * 80)
    for number, column in enumerate(data.columns, start=1):
        print(f"{number:2}. {column}")

    # These are the FCF concepts requested for the project. The dataset may
    # use a different name, or may not contain a particular factor.
    fcf_candidates = {
        "Altitude": ["elevation_m", "altitude", "elevation"],
        "Slope": ["slope", "slope_degree"],
        "Rainfall": ["rainfall_7d_mm", "monthly_rainfall_mm", "rainfall"],
        "TRI": ["tri", "terrain_ruggedness_index"],
        "Distance to River": ["distance_to_river_m", "distance_to_river"],
        "LULC": ["landcover", "lulc", "land_use_land_cover"],
        "Soil": ["soil_type", "soil"],
        "NDVI": ["ndvi"],
        "NDWI": ["ndwi"],
        "Drainage": ["drainage_index", "drainage"],
        "Historical Flood Count": ["historical_flood_count"],
        "Population Density": ["population_density_per_km2", "population_density"],
        "Built-up Percentage": ["built_up_percent", "built_up_percentage"],
    }

    print("\n13 FLOOD CONDITION FACTORS (FCFs)")
    print("-" * 80)
    for factor, candidates in fcf_candidates.items():
        matches = [column for column in candidates if column in data.columns]
        status = ", ".join(matches) if matches else "NOT FOUND"
        print(f"{factor:24} -> {status}")

    district_column = "district" if "district" in data.columns else None
    target_column = (
        "flood_occurrence_current_event"
        if "flood_occurrence_current_event" in data.columns
        else None
    )

    print("\nIMPORTANT PROJECT COLUMNS")
    print("-" * 80)
    print(f"District column: {district_column or 'NOT FOUND'}")
    print(f"Flood target column: {target_column or 'NOT FOUND'}")

    if target_column:
        print("\nFlood target values")
        print(data[target_column].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()