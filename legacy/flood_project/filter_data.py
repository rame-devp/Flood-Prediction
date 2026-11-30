from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "sri_lanka_flood_risk_dataset_25000.csv"
OUTPUT_FILE = BASE_DIR / "data" / "eastern_sl_severity.csv"
EASTERN_DISTRICTS = {"Batticaloa", "Ampara", "Trincomalee"}


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    required_columns = {"district", "inundation_area_sqm"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Input dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    eastern_df = df[df["district"].isin(EASTERN_DISTRICTS)].copy()
    inundation_area = pd.to_numeric(
        eastern_df["inundation_area_sqm"], errors="raise"
    )
    if inundation_area.isna().any():
        raise ValueError(
            "inundation_area_sqm contains missing values in the Eastern "
            "district rows; severity cannot be assigned."
        )

    eastern_df["severity"] = 0
    eastern_df.loc[inundation_area >= 100, "severity"] = 1
    eastern_df.loc[inundation_area > 500, "severity"] = 2

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    eastern_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(eastern_df):,} Eastern district rows to {OUTPUT_FILE}")
    print("Severity counts:")
    print(eastern_df["severity"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
