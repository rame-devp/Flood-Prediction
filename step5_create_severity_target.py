from pathlib import Path

import pandas as pd


INPUT_PATH = Path(__file__).with_name("eastern_sl_flood_data.csv")
OUTPUT_PATH = Path(__file__).with_name("eastern_sl_severity_data.csv")
AREA_COLUMN = "inundation_area_sqm"
SEVERITY_COLUMN = "severity"


def assign_severity(area):
    if area < 100:
        return "Low"
    if area <= 500:
        return "Medium"
    return "High"


def main():
    data = pd.read_csv(INPUT_PATH)
    data[SEVERITY_COLUMN] = data[AREA_COLUMN].apply(assign_severity)
    data.to_csv(OUTPUT_PATH, index=False)

    print("EASTERN SRI LANKA FLOOD SEVERITY TARGET")
    print("=" * 80)
    print("Rules: Low < 100 sqm, Medium 100-500 sqm, High > 500 sqm")
    print(f"Total Eastern samples: {len(data):,}")
    print(f"Saved enriched dataset: {OUTPUT_PATH.name}")

    print("\nSEVERITY DISTRIBUTION")
    print("-" * 80)
    severity_counts = data[SEVERITY_COLUMN].value_counts().reindex(
        ["Low", "Medium", "High"], fill_value=0
    )
    severity_summary = pd.DataFrame(
        {
            "Count": severity_counts,
            "Percentage": severity_counts / len(data) * 100,
        }
    )
    print(severity_summary.to_string(float_format="{:.2f}".format))

    print("\nHIGH-SEVERITY ZONES BY DISTRICT")
    print("-" * 80)
    high_data = data[data[SEVERITY_COLUMN] == "High"]
    high_by_district = high_data["district"].value_counts().reindex(
        ["Ampara", "Batticaloa", "Trincomalee"], fill_value=0
    )
    print(high_by_district.to_string())

    print("\nSEVERITY BY DISTRICT")
    print("-" * 80)
    district_severity = pd.crosstab(
        data["district"],
        data[SEVERITY_COLUMN],
    ).reindex(columns=["Low", "Medium", "High"], fill_value=0)
    print(district_severity.to_string())


if __name__ == "__main__":
    main()