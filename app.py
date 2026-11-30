"""Streamlit dashboard for the Eastern Sri Lanka flood research project.

This is the proposal's demonstration dashboard (Sections 12.6, 12.8, 14.1;
FR-17 to FR-20). Components:
    * district / town selector             (sidebar)
    * severity hazard-map viewer           (model-derived, per town)
    * forecast viewer                      (Bi-LSTM 1-3 day + CHIRPS monthly)
    * model results                        (spatial, hybrid, hold-outs)
    * SHAP / partial-dependence viewer
    * prediction form                      (conditioning factors + rainfall)
    * export buttons                       (CSV / PNG downloads)

Run:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import seaborn as sns
import streamlit as st

from core import data as data_layer
from core import research_results as rr
from core import risk_index as risk
from core import severity

st.set_page_config(page_title="Flood hazard research | Eastern Sri Lanka", page_icon="🌧️", layout="wide")

PALETTE = {"ink": "#14343B", "water": "#176B78", "amber": "#C47A24", "muted": "#62777A"}
SEVERITY_COLOURS = {"Low": [46, 139, 87], "Medium": [230, 160, 30], "High": [200, 50, 40]}

st.markdown(
    f"""
    <style>
    [data-testid="stMetric"] {{ border-left: 3px solid {PALETTE["water"]}; padding: 0.6rem 0.9rem; }}
    .research-note {{ border-left: 4px solid {PALETTE["amber"]}; background: rgba(196,122,36,0.08);
                      padding: 0.8rem 1rem; margin: 0.6rem 0 1.2rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------- helpers
def not_ready(script: str) -> None:
    st.info(f"Results not available yet. Run `.venv\\Scripts\\python.exe {script}` first.")


def show_image(path: Path, caption: str) -> None:
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
        st.download_button(f"Download {path.name}", path.read_bytes(), file_name=path.name,
                           mime="image/png", key=f"dl-{path}")
    else:
        st.caption(f"Image not generated yet: {path.name}")


def download_frame(frame: pd.DataFrame, name: str) -> None:
    st.download_button(f"Download {name}", frame.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=f"dl-{name}")


@st.cache_data
def cached_daily() -> pd.DataFrame | None:
    return rr.daily_observations()


@st.cache_data
def cached_town_map() -> pd.DataFrame | None:
    return rr.town_severity_map()


# ---------------------------------------------------------------- tabs
def render_overview() -> None:
    st.subheader("What this project is")
    st.markdown(
        "A hybrid spatial–temporal framework for flood-hazard severity in Ampara, Batticaloa and "
        "Trincomalee. A **spatial** model scores how flood-prone a place is, a **temporal** "
        "Bi-LSTM forecasts rainfall and river flow 1–3 days ahead, and a **hybrid** meta-model "
        "combines both into a Low / Medium / High severity class."
    )
    st.markdown("#### Data used")
    st.dataframe(pd.DataFrame([
        {"Dataset": "CHIRPS v2.0 monthly rainfall, 6 towns, 2015 – latest", "Type": "Real (satellite + station)",
         "Used for": "Monthly forecast, rainfall context"},
        {"Dataset": "CHIRPS v2.0 daily rainfall, 6 towns (NASA ClimateSERV)", "Type": "Real (satellite + station)",
         "Used for": "LSTM / Bi-LSTM training and testing"},
        {"Dataset": "GloFAS river discharge, 6 towns (Open-Meteo)", "Type": "Modelled from real weather",
         "Used for": "Water-level stand-in (no gauge records available)"},
        {"Dataset": "Kaggle Sri Lanka Flood Risk & Inundation (Eastern rows)", "Type": "SYNTHETIC",
         "Used for": "Spatial severity labels and predictors"},
    ]), hide_index=True, width="stretch")
    st.markdown("#### Proposal components")
    status = [
        ("Logistic Regression, Random Forest, LightGBM, XGBoost baselines", rr.spatial_metrics()),
        ("ANN 13-64-32-16-3 severity classifier", rr.spatial_metrics()),
        ("LSTM / Bi-LSTM rainfall and discharge forecasts (1–3 days)", rr.temporal_metrics()),
        ("Hybrid stacking meta-model", rr.hybrid_metrics()),
        ("Spatial and temporal hold-out tests", rr.spatial_metrics() and rr.temporal_metrics()),
        ("SHAP and partial-dependence analysis", rr.spatial_metrics() and rr.hybrid_metrics()),
        ("Severity hazard map and dashboard", rr.hybrid_metrics()),
    ]
    st.dataframe(pd.DataFrame([{"Component": c, "Status": "Done" if ok else "Not run yet"} for c, ok in status]),
                 hide_index=True, width="stretch")


def render_map(location: str) -> None:
    st.subheader("Severity hazard map")
    town_map = cached_town_map()
    if town_map is None:
        not_ready("scripts/train_hybrid_fusion.py")
        return
    frame = town_map.copy()
    frame["colour"] = frame["severity"].map(SEVERITY_COLOURS)
    frame["radius"] = 2500 + frame["forecast_rain_3d_mm"].clip(lower=0) * 150
    frame["forecast_rain_3d_mm"] = frame["forecast_rain_3d_mm"].round(1)
    selected = frame[frame["town"] == location]
    view = pdk.ViewState(latitude=float(selected["latitude"].iloc[0]) if not selected.empty else 7.9,
                         longitude=float(selected["longitude"].iloc[0]) if not selected.empty else 81.5,
                         zoom=8.3)
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=view,
        layers=[
            pdk.Layer("ScatterplotLayer", frame, get_position="[longitude, latitude]", get_fill_color="colour",
                      get_radius="radius", opacity=0.7, pickable=True, stroked=True, get_line_color=[20, 52, 59],
                      line_width_min_pixels=1),
        ],
        tooltip={"text": "{town} ({district})\nSeverity: {severity}\n3-day forecast rain: {forecast_rain_3d_mm} mm"},
    ))
    st.markdown(
        "<span style='color:rgb(46,139,87)'>●</span> Low &nbsp; "
        "<span style='color:rgb(230,160,30)'>●</span> Medium &nbsp; "
        "<span style='color:rgb(200,50,40)'>●</span> High &nbsp; · hover a circle for the town",
        unsafe_allow_html=True,
    )
    st.caption(
        "Colour = hybrid meta-model severity class; circle size = Bi-LSTM 3-day rainfall forecast. "
        "The spatial part is the district average of the LightGBM score on SYNTHETIC records, so this map "
        "demonstrates the method and is not an official hazard map."
    )
    shown = frame[["town", "district", "severity", "p_low", "p_medium", "p_high",
                   "forecast_rain_3d_mm", "observed_rain_7d_mm", "data_through"]].round(3)
    st.dataframe(shown, hide_index=True, width="stretch")
    download_frame(shown, "town_severity_map.csv")


def render_forecast(location: str) -> None:
    st.subheader(f"Forecast viewer — {location}")
    daily = cached_daily()
    temporal = rr.temporal_metrics()
    if daily is None or temporal is None:
        not_ready("scripts/train_temporal_lstm.py")
    else:
        inputs = rr.latest_temporal_inputs(location)
        site = daily[daily["site"] == location].tail(60)
        forecast = rr.latest_forecast()
        f = forecast[forecast["site"] == location]
        cols = st.columns(4)
        cols[0].metric("Data through", inputs["data_through"])
        cols[1].metric("Observed rain, last 7 days", f"{inputs['observed_rain_7d_mm']:.0f} mm")
        cols[2].metric("Bi-LSTM rain, next 3 days", f"{inputs['forecast_rainfall_mm_3d']:.0f} mm")
        cols[3].metric("Peak discharge, next 3 days", f"{inputs['forecast_discharge_m3s_3d']:.1f} m³/s")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
        ax1.bar(site["date"], site["rainfall_mm"], color="#9cc3e6", label="Observed CHIRPS")
        rain_f = f[f["target"] == "rainfall_mm"]
        ax1.bar(pd.to_datetime(rain_f["forecast_date"]), rain_f["forecast"], color="#c0392b", label="Bi-LSTM forecast")
        ax1.set_ylabel("Rain (mm/day)")
        ax1.legend(fontsize=8)
        ax2.plot(site["date"], site["discharge_m3s"], color=PALETTE["water"], label="GloFAS (modelled)")
        flow_f = f[f["target"] == "discharge_m3s"]
        ax2.plot(pd.to_datetime(flow_f["forecast_date"]), flow_f["forecast"], "o--", color="#c0392b", label="Bi-LSTM forecast")
        ax2.set_ylabel("Discharge (m³/s)")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(f"CHIRPS publishes daily rainfall about a month after the fact, so the forecast starts from the last "
                   f"published day ({inputs['data_through']}). GloFAS discharge may run later than that.")

        st.markdown("#### Accuracy at each lead time (test period 2024 onward)")
        lead = rr.lead_time_metrics()
        st.dataframe(lead, hide_index=True, width="stretch")
        download_frame(lead, "lead_time_metrics.csv")
        show_image(rr.TEMPORAL_DIR / "lead_time_nse.png", "NSE by lead time: deep-learning models vs baselines")
        show_image(rr.TEMPORAL_DIR / "batticaloa_jan2024_forecast.png", "January 2024 floods, Batticaloa (test period)")
        st.markdown("#### Spatial hold-out — Bi-LSTM trained on 5 towns, tested on the 6th")
        for target, result in temporal["targets"].items():
            loto = result["spatial_holdout_leave_one_town_out_bilstm"]
            rows = [{"held-out town": town, **{f"NSE day {r['lead_day']}": r["nse"] for r in leads}}
                    for town, leads in loto.items()]
            st.markdown(f"**{target}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### Monthly CHIRPS forecast (Random Forest)")
    monthly = rr.monthly_metrics()
    if monthly is None:
        not_ready("scripts/train_chirps_rainfall_forecast.py")
        return
    row = next((v for v in monthly["forecast_values"] if v["site"] == location), None)
    hold = monthly["temporal_holdout"]
    if row:
        st.metric(f"Forecast rainfall for {row['forecast_month']}", f"{row['forecast_rainfall_mm']:.0f} mm",
                  help=f"From CHIRPS data through {row['last_observed_month']}")
    st.caption(f"Hold-out {hold['test_start']}–{hold['test_end']}: MAE {hold['model_mae_mm']} mm vs "
               f"{hold['seasonal_naive_lag12_mae_mm']} mm for the same-month-last-year baseline; "
               f"NSE {hold.get('model_nse', 'n/a')}.")


def render_models() -> None:
    st.subheader("Model results")
    st.warning("Severity labels are SYNTHETIC. These scores show the methods work; they are not real-world accuracy.")
    spatial = rr.spatial_metrics()
    if spatial is None:
        not_ready("scripts/train_spatial_severity.py")
        return
    st.markdown("#### Severity classes")
    st.dataframe(pd.DataFrame([{"Class": k, "Rule": v, "Rows": spatial["data"]["class_counts"][k]}
                               for k, v in spatial["data"]["thresholds"].items()]), hide_index=True)
    st.caption(spatial["data"]["threshold_note"])
    st.markdown("#### Spatial models — held-out test (30%)")
    comparison = rr.spatial_comparison()
    st.dataframe(comparison, hide_index=True, width="stretch")
    download_frame(comparison, "spatial_model_comparison.csv")
    show_image(rr.SPATIAL_DIR / "confusion_matrices.png", "Confusion matrices")
    show_image(rr.SPATIAL_DIR / "calibration.png", "Calibration of the flood probability")

    st.markdown("#### Hybrid vs spatial-only vs temporal-only")
    hybrid = rr.hybrid_comparison()
    if hybrid is None:
        not_ready("scripts/train_hybrid_fusion.py")
    else:
        st.dataframe(hybrid, hide_index=True, width="stretch")
        download_frame(hybrid, "hybrid_comparison.csv")
        st.caption(rr.hybrid_metrics()["interpretation"])

    st.markdown("#### Generalisation tests (macro-F1)")
    left, right = st.columns(2)
    with left:
        st.markdown("Leave one district out")
        rows = [{"held-out district": d, **{m: r["f1_macro"] for m, r in res.items()}}
                for d, res in spatial["spatial_holdout_leave_one_district_out"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    with right:
        st.markdown("Train before 2025, test 2025")
        rows = [{"model": m, "macro-F1": r["f1_macro"], "kappa": r["kappa"]}
                for m, r in spatial["temporal_holdout_pre2025_vs_2025"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    st.caption("District labels in the synthetic data do not match the row coordinates, so the district test checks "
               "label transfer rather than geography. The real geographic test is the town hold-out in the forecast tab.")
    st.markdown("#### Cross-validation (5-fold grid search)")
    st.json(spatial["cross_validation"]["results"], expanded=False)
    st.markdown(f"**ANN:** {spatial['ann']['architecture']}, {spatial['ann']['activations']}, "
                f"trained {spatial['ann']['epochs_trained']} epochs.")


def render_explain() -> None:
    st.subheader("Explainability — SHAP and partial dependence")
    st.warning("Explanations describe what the models learned from SYNTHETIC labels, not proven real-world flood drivers.")
    left, right = st.columns(2)
    with left:
        show_image(rr.SPATIAL_DIR / "shap_importance.png", "Spatial LightGBM: SHAP importance")
        show_image(rr.SPATIAL_DIR / "shap_high_class_beeswarm.png", "SHAP values for the High class")
    with right:
        show_image(rr.HYBRID_DIR / "shap_importance.png", "Hybrid meta-model: SHAP importance")
        show_image(rr.HYBRID_DIR / "partial_dependence.png", "Hybrid partial dependence")
    show_image(rr.SPATIAL_DIR / "partial_dependence.png", "Spatial partial dependence")
    vif = rr.vif_table()
    if vif is not None:
        st.markdown("#### Multicollinearity check (VIF)")
        st.dataframe(vif, hide_index=True)


def render_predict(location: str) -> None:
    st.subheader("Try a prediction")
    st.markdown("Enter flood-conditioning factors for a location and, optionally, rainfall readings. "
                "The spatial LightGBM gives a severity score; the hybrid meta-model adds the rainfall/river forecast.")
    try:
        data = data_layer.load_eastern_data()
    except FileNotFoundError:
        st.error("Eastern dataset not found.")
        return
    latest = rr.latest_temporal_inputs(location) or {}
    with st.form("severity_prediction"):
        st.markdown("**Flood-conditioning factors**")
        cols = st.columns(4)
        inputs: dict = {}
        for i, col in enumerate(severity.SPATIAL_NUMERIC):
            series = data[col]
            inputs[col] = cols[i % 4].number_input(col, min_value=float(series.min()), max_value=float(series.max()),
                                                   value=float(series.median()))
        for i, col in enumerate(severity.SPATIAL_CATEGORICAL):
            options = sorted(data[col].dropna().unique().tolist())
            inputs[col] = cols[i % 4].selectbox(col, options)
        st.markdown(f"**Rainfall and river readings** (pre-filled with the latest real data for {location})")
        tcols = st.columns(5)
        temporal = {
            "observed_rain_7d_mm": tcols[0].number_input("Observed rain, 7 days (mm)", 0.0, 2000.0, float(latest.get("observed_rain_7d_mm", 0.0))),
            "observed_rain_30d_mm": tcols[1].number_input("Observed rain, 30 days (mm)", 0.0, 3000.0, float(latest.get("observed_rain_30d_mm", 0.0))),
            "forecast_rainfall_mm_3d": tcols[2].number_input("Forecast rain, 3 days (mm)", 0.0, 1000.0, float(latest.get("forecast_rainfall_mm_3d", 0.0))),
            "discharge_m3s": tcols[3].number_input("River discharge now (m³/s)", 0.0, 10000.0, float(np.nan_to_num(latest.get("discharge_m3s", 0.0)))),
            "forecast_discharge_m3s_3d": tcols[4].number_input("Forecast peak discharge (m³/s)", 0.0, 10000.0, float(np.nan_to_num(latest.get("forecast_discharge_m3s_3d", 0.0)))),
        }
        submitted = st.form_submit_button("Predict severity")
    if not submitted:
        return
    try:
        spatial_p = rr.spatial_probabilities(inputs)
    except FileNotFoundError:
        not_ready("scripts/train_spatial_severity.py")
        return
    cols = st.columns(2)
    cols[0].metric("Spatial model (LightGBM)", severity.CLASS_NAMES[int(np.argmax(spatial_p))])
    cols[0].caption(" · ".join(f"{c} {p:.0%}" for c, p in zip(severity.CLASS_NAMES, spatial_p)))
    try:
        hybrid_p = rr.hybrid_probabilities(spatial_p, temporal)
        cols[1].metric("Hybrid (spatial + forecast)", severity.CLASS_NAMES[int(np.argmax(hybrid_p))])
        cols[1].caption(" · ".join(f"{c} {p:.0%}" for c, p in zip(severity.CLASS_NAMES, hybrid_p)))
    except FileNotFoundError:
        cols[1].info("Hybrid model not trained yet.")
    st.warning("Research output on synthetic labels. Do not use for warnings or evacuation decisions.")


def render_methods() -> None:
    st.subheader("Data, methods and limitations")
    spatial = rr.spatial_metrics()
    temporal = rr.temporal_metrics()
    st.markdown(
        "- **Spatial models:** 13 predictors, stratified 70/30 split, 5-fold CV grid search, balanced class weights.\n"
        "- **Temporal models:** 14-day look-back, 1–3 day lead, trained to 2022, validated 2023, tested 2024 onward.\n"
        "- **Hybrid:** Logistic Regression meta-model on spatial probabilities + Bi-LSTM forecasts + interaction.\n"
        "- **Metrics:** Accuracy, macro-F1, precision, recall, Kappa, AUC, CSI, Brier/ECE; RMSE, MAE, NSE per lead day."
    )
    st.markdown("#### Changes from the proposal")
    st.markdown(
        "- Severity thresholds reconciled (proposal Table 4 gives 0 Medium rows): Low = no flood; Medium/High split at the median flooded area.\n"
        "- Daily CHIRPS rainfall used instead of Department of Meteorology records; GloFAS modelled discharge instead of gauge water level.\n"
        "- Slope, aspect, curvature, TRI, TWI, STI and distance from road are not in the dataset.\n"
        "- No river basin boundary or flood-event inventory was available; six towns represent the three districts.\n"
        "- Python 3.12 instead of 3.10 (all libraries support it)."
    )
    st.markdown("#### Limitations")
    for item in (spatial or {}).get("limitations", []) + (temporal or {}).get("limitations", []):
        st.markdown(f"- {item}")
    st.error("All flood labels are synthetic. This is a research prototype, not an early-warning system "
             "(proposal Section 12.7). Real use would need validation and approval from the Disaster Management Centre.")


def main() -> None:
    st.title("Flood hazard and severity research — Eastern Sri Lanka")
    st.markdown('<div class="research-note"><strong>Research prototype — not an official warning.</strong> '
                "Rainfall and river data are real; flood severity labels are synthetic.</div>",
                unsafe_allow_html=True)
    with st.sidebar:
        st.title("Study controls")
        config = risk.load_config()["towns"]
        district = st.selectbox("District", data_layer.EASTERN_DISTRICTS, index=1)
        towns = [t for t, info in config.items() if info["district"] == district]
        location = st.selectbox("Town", towns)
        st.divider()
        st.caption("InnovateNexus · HDIT research prototype")
    tabs = st.tabs(["Overview", "Hazard map", "Forecasts", "Model results", "SHAP / PDP", "Predict", "Methods"])
    with tabs[0]:
        render_overview()
    with tabs[1]:
        render_map(location)
    with tabs[2]:
        render_forecast(location)
    with tabs[3]:
        render_models()
    with tabs[4]:
        render_explain()
    with tabs[5]:
        render_predict(location)
    with tabs[6]:
        render_methods()


if __name__ == "__main__":
    main()
