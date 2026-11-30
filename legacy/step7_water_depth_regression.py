from pathlib import Path

import pandas as pd


DATASET_PATH = Path(__file__).with_name("eastern_sl_severity_data.csv")
DEPTH_CANDIDATES = [
    "water_depth_m",
    "water_depth_cm",
    "water_depth",
    "depth_m",
    "depth_cm",
]


def main():
    data = pd.read_csv(DATASET_PATH)
    available_depth_columns = [
        column for column in DEPTH_CANDIDATES if column in data.columns
    ]

    print("STEP 7: EASTERN SRI LANKA WATER-DEPTH REGRESSION")
    print("=" * 80)
    print(f"Dataset: {DATASET_PATH.name}")
    print(f"Rows: {len(data):,}")

    if not available_depth_columns:
        print("\nBLOCKED: No water-depth target column exists in this dataset.")
        print("Checked column names:")
        print("  " + ", ".join(DEPTH_CANDIDATES))
        print("\nAvailable related column:")
        if "inundation_area_sqm" in data.columns:
            print("  inundation_area_sqm (area, not water depth)")
        print("\nA water-depth model cannot be trained without measured depth values.")
        print("Do not substitute inundation_area_sqm: it measures a different quantity.")
        print("\nTo continue Step 7, add a depth column to the dataset, for example:")
        print("  water_depth_m")
        print("Then rerun this script and the regression implementation can be added.")
        return

    print(f"Water-depth target found: {available_depth_columns[0]}")
    print("The regression implementation can now use this verified target column.")


if __name__ == "__main__":
    main()