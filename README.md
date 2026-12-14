# FloodGuard — flood hazard and severity research for Eastern Sri Lanka

InnovateNexus (HDIT) research prototype for Ampara, Batticaloa and Trincomalee.
It follows the project proposal *AI-Based Flood Hazard Detection and Severity
Classification in Eastern Sri Lanka: A Hybrid Spatial–Temporal Machine Learning
and Deep Learning Framework*.

> **Research prototype — not an early-warning system.** The website's flood-severity
> models are trained on real satellite-observed flooding (Copernicus GFM, 2015–2026)
> and real terrain, land, soil, rainfall and access data. The earlier Streamlit
> experiments used a synthetic Kaggle dataset. Do not use outputs for warnings,
> evacuation or other emergency decisions (proposal Section 12.7).

## Who did what

**Team InnovateNexus:** the research question, the proposal, the choice of study
area and data sources, the requirement that all data be real (not synthetic),
the review and testing of the results, and the presentations.



## What is real and what is synthetic

| Data | Type | File |
|---|---|---|
| CHIRPS v2.0 monthly rainfall, 6 towns, Jan 2015 – latest month | **Real** (satellite + station) | `data/chc/eastern_sri_lanka_chirps_monthly_*.csv` |
| CHIRPS v2.0 daily rainfall, 6 towns (NASA SERVIR ClimateSERV) | **Real** | `data/daily/chirps_daily_rainfall.csv` |
| GloFAS daily river discharge, 6 towns (Open-Meteo Flood API) | **Modelled** from real weather; stands in for gauge water level | `data/daily/glofas_daily_discharge.csv` |
| Copernicus GFM flood extent, 3,423 Sentinel-1 scenes, 2015–2026 | **Real** (satellite-observed; the website's severity labels) | `data/real/gfm_gn_flood_events.csv` |
| Copernicus DEM, ESA WorldCover, WorldPop, SoilGrids, CHIRPS grids, Sentinel-2, OpenStreetMap | **Real** (35 factors per 100 m cell) | `data/real/eastern_sl_real_training.csv` |
| Kaggle "Sri Lanka Flood Risk & Inundation" (3,022 Eastern rows) | **Synthetic** (`is_synthetic = True` on every row; coordinates do not match district labels). Earlier Streamlit experiment only; the website does not use it | `eastern_sl_flood_data.csv` |

How the real dataset is built, and its limits: `data/real/DATA_CARD.md`.

The six towns are Batticaloa Town, Kattankudy (Batticaloa), Ampara Town,
Kalmunai (Ampara), Trincomalee Town and Kinniya (Trincomalee).

## Pipeline (proposal Phases 1–8)

Run in this order from the project folder (Windows paths shown; on macOS/Linux
use `.venv/bin/python` and forward slashes):

```powershell
# 1. Data
.\.venv\Scripts\python.exe scripts\download_chirps.py              # monthly CHIRPS rasters
.\.venv\Scripts\python.exe scripts\fetch_daily_hydrology.py        # daily CHIRPS + GloFAS
# 2. Monthly rainfall forecast (Random Forest; also writes the town CSV)
.\.venv\Scripts\python.exe scripts\train_chirps_rainfall_forecast.py --overwrite
# 3. Spatial severity: LR, RF, LightGBM, XGBoost, ANN 13-64-32-16-3, VIF, SHAP, PDP
.\.venv\Scripts\python.exe scripts\train_spatial_severity.py
# 4. Temporal: LSTM and Bi-LSTM, 1-3 day rainfall and discharge forecasts
.\.venv\Scripts\python.exe scripts\train_temporal_lstm.py
# 5. Hybrid stacking meta-model (needs steps 3 and 4)
.\.venv\Scripts\python.exe scripts\train_hybrid_fusion.py
```

The real dataset and its models are built on GitHub's servers by the
**Real data pipeline** action (`.github/workflows/real-data.yml`:
`scripts/real_data/s00`–`s08` and `scripts/train_real_severity.py`, about 2 hours).
It commits the small outputs to `data/real/` and `experiments/real_severity/`.

| Proposal item | Where |
|---|---|
| 3-class severity labels (Table 4, reconciled) | `core/severity.py` |
| Metrics: macro-F1, Kappa, AUC, CSI, Brier/ECE, RMSE, MAE, NSE, VIF | `core/evaluation.py` |
| Baselines + ANN + CV grid search + hold-outs + SHAP/PDP | `scripts/train_spatial_severity.py` → `experiments/spatial_severity/` |
| LSTM / Bi-LSTM, temporal and leave-one-town-out hold-outs | `scripts/train_temporal_lstm.py` → `experiments/temporal_lstm/` |
| Hybrid fusion + SHAP/PDP | `scripts/train_hybrid_fusion.py` → `experiments/hybrid_fusion/` |
| Streamlit dashboard: map, forecast, SHAP viewers, input form, export | `app.py`, `core/research_results.py` |
| Real-data severity models + website files | `scripts/train_real_severity.py` → `experiments/real_severity/`, `scripts/real_data/s08_web_export.py` → `data/real/web/` |

## Results

| Component | Data | Main result |
|---|---|---|
| Real-data severity (5 models, 30% of 10 km blocks held out) | Real labels (GFM) | Best macro-F1: Random Forest 0.656 (XGBoost 0.652, LightGBM 0.650, LR 0.631, ANN 0.615); Kappa 0.50, AUC 0.85. Leaving out a whole district: macro-F1 0.55–0.64. Main drivers (SHAP): elevation, height above drainage, slope |
| Spatial severity (5 models, 907 test rows), 2 Nov 2026 | Synthetic labels | Best macro-F1: LightGBM 0.544 (RF 0.543, XGBoost 0.517, ANN 0.505, LR 0.479) |
| Bi-LSTM river discharge, test 2024+ | Real/modelled | NSE 0.91 / 0.79 / 0.69 at 1 / 2 / 3 days; persistence 0.90 / 0.73 / 0.58 |
| Bi-LSTM discharge, leave-one-town-out | Real/modelled | Day-1 NSE 0.88–0.92 on the unseen town |
| Bi-LSTM daily rainfall, test 2024+ | Real | NSE 0.07 at day 1, about the same as climatology (0.08) |
| Hybrid meta-model | Synthetic labels | Macro-F1 0.476; temporal inputs add +0.007 over the spatial-only meta-model |
| Monthly CHIRPS Random Forest, 2023–2026 test | Real | MAE 77.2 mm vs 77.3 mm for the same-month-last-year baseline |

Full numbers: `experiments/*/metrics.json` and `audit_output/PROPOSAL_TRACEABILITY_MATRIX.csv`.
The updated slides are in `Project_Presentation_updated.pptx`; the earlier
deck is unchanged.

## Run the dashboards

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
run.bat              # Streamlit research dashboard (the proposal's dashboard)
run.bat react        # React + FastAPI site on the real dataset, http://127.0.0.1:8000
```

On macOS/Linux: `./run.sh` (Streamlit) or `./run.sh react`. The React site
needs `cd frontend && npm install && npm run build` first.

## Changes from the proposal

- **Severity thresholds.** Table 4 (Low < 100, Medium 100–500, High > 500 sqm)
  gives zero Medium rows, because every non-flood row is 0 sqm and every flood
  is at least 648 sqm. As Table 4 allows, the thresholds were reconciled:
  Low = no flood, Medium/High split at the median flooded area.
- **Dynamic data.** No Department of Meteorology, Irrigation Department or
  Disaster Management Centre records were obtained. CHIRPS daily rainfall is
  used for rainfall, and GloFAS modelled discharge stands in for water level.
- **Lead times.** 1–3 days, as proposed, using the daily data. The older
  monthly forecaster is kept as an extra.
- **Spatial predictors.** Slope, aspect, curvature, TRI, TWI, STI and distance
  from road are not in the dataset; 13 available predictors are used.
- **Basin.** No basin boundary was available; six towns represent the three
  districts.
- **Python 3.12** instead of 3.10 (all libraries support it).

## Limitations

- Real dataset: see the limitations in `data/real/DATA_CARD.md` (radar sees
  flooding only every 6–12 days and not under dense vegetation or in towns;
  severity means flood frequency, not depth or damage).
- Earlier experiment: flood labels are synthetic, so classification and hybrid scores test the
  method, not real-world skill. Comparison with Kurugama et al. (2024) is shown
  side by side but is not like-for-like.
- The district hold-out on the synthetic data checks label transfer, not
  geography, because row coordinates do not match districts. The real
  geographic test is the leave-one-town-out test on the rainfall/discharge data.
- The hybrid model joins synthetic rows to real rainfall by district town and
  `generation_date`, which is not a flood-event date.

## Other folders

- `core/` — data, models, evaluation and dashboard helpers.
- `backend/`, `frontend/` — FastAPI + React scenario site (extra to the proposal).
- `experiments/` — saved models, metrics and figures for every experiment.
- `audit_output/` — earlier audit reports and the first severity prototype.
- `step1_…` to `step9_…` — the original exploratory scripts.
- `legacy/` — superseded files kept for the record.
