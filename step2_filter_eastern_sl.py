from pathlib import Path

import pandas as pd


DATASET_PATH = Path(__file__).with_name("sri_lanka_flood_risk_dataset_25000.csv")
OUTPUT_PATH = Path(__file__).with_name("eastern_sl_flood_data.csv")
EASTERN_DISTRICTS = ["Batticaloa", "Ampara", "Trincomalee"]
TARGET_COLUMN = "flood_occurrence_current_event"


def main():
    data = pd.read_csv(DATASET_PATH)

    print("ALL DISTRICTS IN THE DATASET")
    print("=" * 80)
    print(data["district"].value_counts(dropna=False).to_string())

    eastern_data = data[data["district"].isin(EASTERN_DISTRICTS)].copy()
    eastern_data.to_csv(OUTPUT_PATH, index=False)

    flooded_count = (eastern_data[TARGET_COLUMN] == "Yes").sum()
    non_flooded_count = (eastern_data[TARGET_COLUMN] == "No").sum()
    total_count = len(eastern_data)

    print("\nEASTERN SRI LANKA FILTER")
    print("=" * 80)
    print(f"Selected districts: {', '.join(EASTERN_DISTRICTS)}")
    print(f"Total samples:      {total_count:,}")
    print(f"Flooded samples:    {flooded_count:,}")
    print(f"Non-flooded:        {non_flooded_count:,}")
    print(f"Flood class balance: {flooded_count / total_count:.2%}")
    print(f"Non-flood balance:   {non_flooded_count / total_count:.2%}")
    print(f"Saved filtered data: {OUTPUT_PATH.name}")

    print("\nDISTRICT-WISE DISTRIBUTION")
    print("=" * 80)
    district_distribution = pd.crosstab(
        eastern_data["district"],
        eastern_data[TARGET_COLUMN],
        margins=True,
    )
    print(district_distribution.to_string())

    print("\nDISTRICT-WISE SAMPLE COUNTS")
    print("=" * 80)
    print(eastern_data["district"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()