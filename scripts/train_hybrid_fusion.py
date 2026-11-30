"""Hybrid spatial-temporal fusion (proposal Section 12.12, FR-10, FR-15, FR-16).

Steps (exactly as in the proposal):
  1. Spatial model -> susceptibility score per location
     (LightGBM class probabilities; out-of-fold on the training split, from
     experiments/spatial_severity/spatial_scores.csv).
  2. Temporal model -> forecast per town and day
     (Bi-LSTM 3-day rainfall total and 3-day peak discharge, plus observed
     7/30-day rainfall, from experiments/temporal_lstm/temporal_daily_features.csv).
  3. Spatial score + temporal forecast + their interaction -> Logistic
     Regression meta-model.
  4. Meta-model outputs the final Low / Medium / High class.

Compared against spatial-only, temporal-only and the Kurugama et al. (2024)
reference values. Explained with SHAP (LinearExplainer) and partial dependence.

HOW THE TWO SOURCES ARE JOINED: each synthetic row is matched to the real
CHIRPS/GloFAS series of its district's main town on its ``generation_date``.
Because the rows are synthetic and that date is not a flood-event date, this
demonstrates the fusion method; it cannot show a real-world gain.

Usage:
    .venv\\Scripts\\python.exe scripts\\train_hybrid_fusion.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import evaluation, severity

SPATIAL_SCORES = PROJECT_ROOT / "experiments" / "spatial_severity" / "spatial_scores.csv"
TEMPORAL_FEATURES = PROJECT_ROOT / "experiments" / "temporal_lstm" / "temporal_daily_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_fusion"
DISTRICT_TOWN = {"Ampara": "Ampara Town", "Batticaloa": "Batticaloa Town", "Trincomalee": "Trincomalee Town"}
CLASS_NAMES = severity.CLASS_NAMES
SPATIAL_COLS = ["spatial_p_medium", "spatial_p_high"]
TEMPORAL_COLS = ["forecast_rainfall_mm_3d", "forecast_discharge_m3s_3d", "observed_rain_7d_mm",
                 "observed_rain_30d_mm", "discharge_m3s"]
INTERACTION = "spatial_flood_x_forecast_rain"
KURUGAMA_2024 = {"f1": 0.907, "auc": 0.970, "kappa": 0.813}


def meta_model() -> Pipeline:
    return Pipeline([("scale", StandardScaler()),
                     ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))])


def load_joined() -> pd.DataFrame:
    for path in (SPATIAL_SCORES, TEMPORAL_FEATURES):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run the spatial and temporal scripts first.")
    spatial = pd.read_csv(SPATIAL_SCORES)
    spatial["site"] = spatial["district"].map(DISTRICT_TOWN)
    spatial["date"] = pd.to_datetime(spatial["generation_date"])
    temporal = pd.read_csv(TEMPORAL_FEATURES, parse_dates=["date"])
    joined = spatial.merge(temporal, on=["site", "date"], how="left")
    joined[INTERACTION] = (joined["spatial_p_medium"] + joined["spatial_p_high"]) * joined["forecast_rainfall_mm_3d"]
    return joined


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joined = load_joined()
    hybrid_cols = SPATIAL_COLS + TEMPORAL_COLS + [INTERACTION]
    complete = joined.dropna(subset=hybrid_cols)
    dropped = int(len(joined) - len(complete))
    train = complete[complete["split"] == "train"]
    test = complete[complete["split"] == "test"]
    y_train, y_test = train["severity"].to_numpy(), test["severity"].to_numpy()

    results, probabilities = {}, {}
    probabilities["Spatial only (LightGBM)"] = test[["spatial_p_low", "spatial_p_medium", "spatial_p_high"]].to_numpy()
    fitted = {}
    # "Meta-model, spatial inputs only" isolates the effect of the meta-model
    # itself from the effect of adding the temporal inputs.
    for name, cols in (("Meta-model, spatial inputs only", SPATIAL_COLS),
                       ("Temporal only (Bi-LSTM features + LR)", TEMPORAL_COLS),
                       ("Hybrid (stacking LR meta-model)", hybrid_cols)):
        model = meta_model().fit(train[cols], y_train)
        fitted[name] = (model, cols)
        probabilities[name] = model.predict_proba(test[cols])
    for name, probs in probabilities.items():
        results[name] = evaluation.classification_metrics(y_test, probs, CLASS_NAMES)

    comparison = pd.DataFrame([
        {"model": name, **{k: r[k] for k in ("accuracy", "f1_macro", "kappa", "auc_ovr_macro", "csi_flood",
                                             "brier_multiclass", "expected_calibration_error")}}
        for name, r in results.items()
    ])
    comparison = pd.concat([comparison, pd.DataFrame([{
        "model": "Kurugama et al. (2024) - binary, Rathnapura, real data",
        "f1_macro": KURUGAMA_2024["f1"], "kappa": KURUGAMA_2024["kappa"], "auc_ovr_macro": KURUGAMA_2024["auc"],
    }])], ignore_index=True)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # SHAP for the hybrid meta-model (linear explainer on scaled inputs).
    hybrid, cols = fitted["Hybrid (stacking LR meta-model)"]
    scaled_train = hybrid.named_steps["scale"].transform(train[cols])
    scaled_test = hybrid.named_steps["scale"].transform(test[cols])
    explainer = shap.LinearExplainer(hybrid.named_steps["model"], shap.maskers.Independent(scaled_train, max_samples=len(scaled_train)))
    values = explainer.shap_values(scaled_test)
    values = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    if values.ndim == 3 and values.shape[1] != len(cols):
        values = np.moveaxis(values, 1, -1)
    mean_abs = np.abs(values).mean(axis=(0, 2)) if values.ndim == 3 else np.abs(values).mean(axis=0)
    ranking = sorted(zip(cols, mean_abs), key=lambda kv: kv[1], reverse=True)
    pd.DataFrame(ranking, columns=["feature", "mean_abs_shap"]).to_csv(OUTPUT_DIR / "shap_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names, scores = zip(*ranking)
    colours = ["#2f6f9f" if n in SPATIAL_COLS else "#c0392b" if n in TEMPORAL_COLS else "#7d3c98" for n in names]
    ax.barh(names[::-1], scores[::-1], color=colours[::-1])
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("Hybrid meta-model SHAP (SYNTHETIC labels)\nblue = spatial, red = temporal, purple = interaction",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "shap_importance.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, feature in zip(axes, ["spatial_p_high", "forecast_rainfall_mm_3d"]):
        pdp = partial_dependence(hybrid, test[cols], [feature], kind="average", grid_resolution=25)
        for i, cls in enumerate(CLASS_NAMES):
            ax.plot(pdp["grid_values"][0], pdp["average"][i], label=cls)
        ax.set_xlabel(feature)
    axes[0].set_ylabel("Predicted probability")
    axes[0].legend(fontsize=8)
    fig.suptitle("Partial dependence - hybrid meta-model (SYNTHETIC labels)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "partial_dependence.png", dpi=150)
    plt.close(fig)

    joblib.dump({"meta_model": hybrid, "features": cols, "class_names": CLASS_NAMES,
                 "district_town": DISTRICT_TOWN, "synthetic_labels": True}, OUTPUT_DIR / "hybrid_model.joblib")
    hybrid_f1 = results["Hybrid (stacking LR meta-model)"]["f1_macro"]
    meta_spatial_f1 = results["Meta-model, spatial inputs only"]["f1_macro"]
    spatial_f1 = results["Spatial only (LightGBM)"]["f1_macro"]
    summary = {
        "status": "hybrid fusion pipeline demonstrated on SYNTHETIC labels + REAL rainfall/discharge",
        "rows": {"joined": int(len(joined)), "dropped_missing_temporal": dropped,
                 "train": int(len(train)), "test": int(len(test))},
        "join": "district main town + generation_date (not a real flood-event date)",
        "meta_model": "LogisticRegression (multinomial, balanced class weights, standardised inputs)",
        "features": {"spatial": SPATIAL_COLS, "temporal": TEMPORAL_COLS, "interaction": INTERACTION},
        "results": results,
        "hybrid_minus_spatial_f1_macro": round(hybrid_f1 - spatial_f1, 4),
        "hybrid_minus_meta_spatial_only_f1_macro": round(hybrid_f1 - meta_spatial_f1, 4),
        "shap_ranking": [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in ranking],
        "kurugama_2024_reference": KURUGAMA_2024,
        "interpretation": (
            f"Hybrid macro-F1 {hybrid_f1:.3f} vs spatial-only {spatial_f1:.3f}. Most of the gap comes from the "
            f"balanced-weight meta-model itself (spatial inputs only: {meta_spatial_f1:.3f}); adding the "
            f"temporal inputs changes macro-F1 by {hybrid_f1 - meta_spatial_f1:+.3f}. The synthetic labels were "
            "not generated from real rainfall on real dates, so the temporal branch cannot add skill here. "
            "A real gain can only be tested with a verified flood-event inventory."
        ),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
