"""
scenario_risk_index.py
----------------------
Scenario-Based Flood Risk Index prediction for specific locations
in Eastern Sri Lanka (Batticaloa, Ampara, Trincomalee districts).

Risk Index (0 to 1) =
      0.35 * Rainfall / 200
    + 0.25 * Water_Level / 5.0
    + 0.20 * (1 - Elevation / 100)
    + 0.15 * (1 - Distance_to_River / 5000)
    + 0.05 * Historical_Floods / 10
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # save charts without opening a window
import matplotlib.pyplot as plt
import seaborn as sns

# Make emoji print correctly in the Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------
# STEP 1: PATHS
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "eastern_sl_severity.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# ---------------------------------------------------------------
# STEP 2: FORMULA SETTINGS (weights and maximum values)
# ---------------------------------------------------------------
WEIGHTS = {
    "rainfall": 0.35,
    "water_level": 0.25,
    "elevation": 0.20,
    "river_distance": 0.15,
    "history": 0.05,
}
MAX_RAINFALL = 200.0      # mm
MAX_WATER_LEVEL = 5.0     # m
MAX_ELEVATION = 100.0     # m
MAX_RIVER_DIST = 5000.0   # m
MAX_HISTORY = 10.0        # number of past floods

# ---------------------------------------------------------------
# STEP 3: SCENARIOS (5)
# ---------------------------------------------------------------
SCENARIOS = {
    "Normal":         {"rainfall": 50,  "water_level": 1.2},
    "Moderate":       {"rainfall": 100, "water_level": 2.0},
    "Heavy":          {"rainfall": 150, "water_level": 2.8},
    "Extreme":        {"rainfall": 200, "water_level": 3.5},
    "Climate Change": {"rainfall": 180, "water_level": 3.2},
}

# ---------------------------------------------------------------
# STEP 4: LOCATIONS (6)
# ---------------------------------------------------------------
LOCATIONS = {
    "Batticaloa Town":  {"elevation": 5,  "distance_to_river": 200, "historical_floods": 8},
    "Kattankudy":       {"elevation": 4,  "distance_to_river": 300, "historical_floods": 6},
    "Ampara Town":      {"elevation": 12, "distance_to_river": 540, "historical_floods": 5},
    "Kalmunai":         {"elevation": 6,  "distance_to_river": 400, "historical_floods": 7},
    "Trincomalee Town": {"elevation": 8,  "distance_to_river": 310, "historical_floods": 4},
    "Kinniya":          {"elevation": 3,  "distance_to_river": 150, "historical_floods": 9},
}

# Colours used for the risk class lines in the charts
RISK_COLORS = {"Low": "#2ecc71", "Medium": "#f1c40f",
               "High": "#e67e22", "Critical": "#e74c3c"}


# ---------------------------------------------------------------
# STEP 5: LOAD DATASET
# ---------------------------------------------------------------
def load_dataset(path=DATA_FILE):
    """Load the severity dataset. The formula does not need it,
    but we load it to confirm the project data is available."""
    for candidate in (Path(path), BASE_DIR / "eastern_sl_severity.csv"):
        if candidate.exists():
            df = pd.read_csv(candidate)
            print(f"[OK] Dataset loaded: {candidate.name}")
            print(f"     Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
            print(f"     Column names: {list(df.columns)}\n")
            return df
    print("[WARNING] eastern_sl_severity.csv not found. "
          "Continuing, because the risk formula does not need it.\n")
    return None


# ---------------------------------------------------------------
# STEP 6: CORE FUNCTIONS
# ---------------------------------------------------------------
def _normalize(value, maximum):
    """Scale a value to the 0-1 range. Values above max are capped at 1."""
    return float(np.clip(value / maximum, 0.0, 1.0))


def calculate_risk_index(rainfall, water_level, elevation,
                         distance_to_river, historical_floods):
    """Return the Risk Index (0 to 1), rounded to 4 decimals.

    Raises ValueError if any input is negative.
    """
    inputs = {"rainfall": rainfall, "water_level": water_level,
              "elevation": elevation, "distance_to_river": distance_to_river,
              "historical_floods": historical_floods}
    for name, value in inputs.items():
        if value < 0:
            raise ValueError(f"{name} cannot be negative (got {value})")

    risk = (
        WEIGHTS["rainfall"]         * _normalize(rainfall, MAX_RAINFALL)
        + WEIGHTS["water_level"]    * _normalize(water_level, MAX_WATER_LEVEL)
        + WEIGHTS["elevation"]      * (1 - _normalize(elevation, MAX_ELEVATION))
        + WEIGHTS["river_distance"] * (1 - _normalize(distance_to_river, MAX_RIVER_DIST))
        + WEIGHTS["history"]        * _normalize(historical_floods, MAX_HISTORY)
    )
    return round(risk, 4)


def classify_risk(risk_index):
    """Return (label, emoji) for a Risk Index.

    Low      : < 0.25
    Medium   : 0.25 to < 0.50
    High     : 0.50 to 0.75 (0.75 is included in High)
    Critical : > 0.75
    """
    if not 0 <= risk_index <= 1:
        raise ValueError(f"Risk index must be between 0 and 1 (got {risk_index})")
    if risk_index < 0.25:
        return "Low", "🟢"
    if risk_index < 0.50:
        return "Medium", "🟡"
    if risk_index <= 0.75:
        return "High", "🟠"
    return "Critical", "🔴"


# ---------------------------------------------------------------
# STEP 7: MAIN PIPELINE (locations x scenarios)
# ---------------------------------------------------------------
def run_pipeline():
    rows = []
    for loc_name, loc in LOCATIONS.items():
        for scen_name, scen in SCENARIOS.items():
            ri = calculate_risk_index(
                rainfall=scen["rainfall"],
                water_level=scen["water_level"],
                elevation=loc["elevation"],
                distance_to_river=loc["distance_to_river"],
                historical_floods=loc["historical_floods"],
            )
            label, emoji = classify_risk(ri)
            rows.append({
                "Location": loc_name,
                "Scenario": scen_name,
                "Rainfall_mm": scen["rainfall"],
                "Water_Level_m": scen["water_level"],
                "Elevation_m": loc["elevation"],
                "Distance_to_River_m": loc["distance_to_river"],
                "Historical_Floods": loc["historical_floods"],
                "Risk_Index": ri,
                "Risk_Level": label,
                "Symbol": emoji,
            })
    return pd.DataFrame(rows)


def save_results(df):
    OUTPUT_DIR.mkdir(exist_ok=True)
    full_path = OUTPUT_DIR / "scenario_risk_results.csv"
    matrix_path = OUTPUT_DIR / "scenario_risk_matrix.csv"

    df.drop(columns="Symbol").to_csv(full_path, index=False)
    matrix = df.pivot(index="Location", columns="Scenario", values="Risk_Index")
    matrix = matrix.loc[list(LOCATIONS), list(SCENARIOS)]
    matrix.to_csv(matrix_path)

    print(f"[SAVED] {full_path}")
    print(f"[SAVED] {matrix_path}\n")
    return matrix


def print_table(df):
    """Print a formatted Location x Scenario table."""
    df = df.copy()
    df["Cell"] = df.apply(lambda r: f"{r['Risk_Index']:.4f} {r['Symbol']}", axis=1)
    table = df.pivot(index="Location", columns="Scenario", values="Cell")
    table = table.loc[list(LOCATIONS), list(SCENARIOS)]

    print("=" * 100)
    print("SCENARIO-BASED FLOOD RISK INDEX - EASTERN SRI LANKA")
    print("=" * 100)
    print(table.to_string())
    print("-" * 100)
    print("Legend: 🟢 Low (<0.25)  🟡 Medium (0.25-0.50)  "
          "🟠 High (0.50-0.75)  🔴 Critical (>0.75)")
    print("=" * 100 + "\n")


# ---------------------------------------------------------------
# STEP 8: VISUALIZATION
# ---------------------------------------------------------------
def plot_bar_chart(df):
    """Grouped bar chart: Risk Index by scenario for each location."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(13, 7))
    sns.barplot(data=df, x="Location", y="Risk_Index", hue="Scenario",
                order=list(LOCATIONS), hue_order=list(SCENARIOS),
                palette="viridis", ax=ax)

    # Dashed lines showing the risk class boundaries
    for level, colour, text in [(0.25, RISK_COLORS["Medium"], "Medium"),
                                (0.50, RISK_COLORS["High"], "High"),
                                (0.75, RISK_COLORS["Critical"], "Critical")]:
        ax.axhline(level, color=colour, linestyle="--", linewidth=1.3)
        ax.text(5.55, level + 0.008, f"{text} ≥ {level}", color=colour,
                fontsize=9, ha="right", fontweight="bold")

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Location", fontsize=12)
    ax.set_ylabel("Flood Risk Index (0 to 1)", fontsize=12)
    ax.set_title("Flood Risk Index by Scenario and Location - Eastern Sri Lanka",
                 fontsize=14, fontweight="bold")
    ax.legend(title="Scenario", loc="upper left", ncol=5, fontsize=9)
    plt.xticks(rotation=15)
    plt.tight_layout()

    path = FIG_DIR / "risk_index_bar_chart.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_heatmap(matrix):
    """Heatmap: Locations x Scenarios."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(matrix, annot=True, fmt=".3f", cmap="YlOrRd",
                vmin=0, vmax=1, linewidths=0.6, linecolor="white",
                cbar_kws={"label": "Flood Risk Index"}, ax=ax)

    ax.set_title("Flood Risk Index Heatmap: Locations × Scenarios",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Scenario", fontsize=12)
    ax.set_ylabel("Location", fontsize=12)
    plt.tight_layout()

    path = FIG_DIR / "risk_index_heatmap.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ---------------------------------------------------------------
# STEP 9: RUN EVERYTHING
# ---------------------------------------------------------------
def main():
    load_dataset()
    results = run_pipeline()
    matrix = save_results(results)
    print_table(results)
    plot_bar_chart(results)
    plot_heatmap(matrix)
    print("\nDone.")


if __name__ == "__main__":
    main()
