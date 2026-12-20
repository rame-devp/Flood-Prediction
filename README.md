# FloodGuard — flood hazard and severity research for Eastern Sri Lanka

InnovateNexus (HDIT) research prototype for Ampara, Batticaloa and Trincomalee.
It follows the project proposal *AI-Based Flood Hazard Detection and Severity
Classification in Eastern Sri Lanka: A Hybrid Spatial–Temporal Machine Learning
and Deep Learning Framework*.

> **Research prototype — not an early-warning system.** All data is historical
> observed, satellite or modelled data; no synthetic data is used. Do not use
> outputs for warnings, evacuation or other emergency decisions (proposal Section 12.7).

## At a glance

| | |
|---|---|
| **What it does** | Shows where and how often each village (GN division) flooded, predicts flood severity from land and weather factors, and forecasts river flow 1–3 days ahead |
| **Area** | Ampara, Batticaloa and Trincomalee |
| **Data** | Historical satellite, measured and modelled data. No synthetic data |
| **Models** | Machine learning (Logistic Regression, Random Forest, LightGBM, XGBoost) and deep learning (ANN, LSTM, Bi-LSTM) |
| **Hybrid model** | A two-branch deep network (weather history + land factors), trained on satellite data to 17 December 2026 |
| **In progress** | Live village prediction on the website |
| **New to the project?** | Read the [team guide](docs/TEAM_GUIDE.md) (English and Tamil) |

## Run it (Windows)

**Double-click `start.bat`.** The first run installs what is missing (needs Python
3.12, Node.js and internet), then the browser opens at http://127.0.0.1:8000.
Keep the black window open; closing it stops the site. Live rainfall and river
flow load by themselves and need internet.

To run it by hand instead, in PowerShell from the project folder:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

`.\run.bat` starts the Streamlit research dashboard.

## Who did what

**Team InnovateNexus:** the research question, the proposal, the choice of study
area and data sources, the requirement that all data be real (not synthetic),
the review and testing of the results, and the presentations.



## Data

| Data | Type | File |
|---|---|---|
| CHIRPS v2.0 monthly rainfall, 6 towns, Jan 2015 – latest month | Satellite + station | `data/chc/eastern_sri_lanka_chirps_monthly_*.csv` |
| CHIRPS v2.0 daily rainfall, 6 towns (NASA SERVIR ClimateSERV) | Satellite + station | `data/daily/chirps_daily_rainfall.csv` |
| GloFAS daily river discharge, 6 towns (Open-Meteo Flood API) | **Modelled** from real weather; stands in for gauge water level | `data/daily/glofas_daily_discharge.csv` |
| Copernicus GFM flood extent, 3,438 Sentinel-1 scenes, 2015–2026 | Satellite-observed (the severity labels) | `data/real/gfm_gn_flood_events.csv` |
| Copernicus DEM, ESA WorldCover, WorldPop, SoilGrids, CHIRPS grids, Sentinel-2, OpenStreetMap | 35 factors per 100 m cell | `data/real/eastern_sl_real_training.csv` |

How the real dataset is built, and its limits: `data/real/DATA_CARD.md`.

The six towns are Batticaloa Town, Kattankudy (Batticaloa), Ampara Town,
Kalmunai (Ampara), Trincomalee Town and Kinniya (Trincomalee).

## Pipeline

```powershell
# 1. Daily rainfall and discharge
.\.venv\Scripts\python.exe scripts\fetch_daily_hydrology.py
# 2. Flood labels and the 35 factors (scripts/real_data/s00 ... s07), then
.\.venv\Scripts\python.exe scripts\train_real_severity.py
.\.venv\Scripts\python.exe scripts\real_data\s08_web_export.py
# 3. LSTM and Bi-LSTM, 1-3 day forecasts
.\.venv\Scripts\python.exe scripts\train_temporal_lstm.py
```

| Proposal item | Where |
|---|---|
| Machine learning (LR, Random Forest, LightGBM, XGBoost) and ANN, hold-outs, SHAP | `scripts/train_real_severity.py` → `experiments/real_severity/` |
| Deep learning: LSTM / Bi-LSTM, temporal and leave-one-town-out hold-outs | `scripts/train_temporal_lstm.py` → `experiments/temporal_lstm/` |
| Hybrid spatial–temporal model | `scripts/train_real_hybrid.py` → `experiments/real_hybrid/` |
| Metrics | `core/evaluation.py` |
| Streamlit dashboard | `app.py` |
| Website | `backend/`, `frontend/` |

## Results

| Component | Main result |
|---|---|
| Severity by place (5 models, 30% of 10 km blocks held out) | Best macro-F1: LightGBM 0.666, Kappa 0.51, AUC 0.85 (Random Forest 0.653, XGBoost 0.639, ANN 0.633, LR 0.625). Leaving out a whole district, LightGBM macro-F1 0.53–0.59. Main drivers (SHAP): elevation, height above drainage, slope |
| Hybrid on a given day, test 2024+ | Two-branch deep network: macro-F1 0.481 (XGBoost 0.475, stacked hybrid 0.433, weather only 0.380), AUC 0.92. Unseen places: 0.502 |
| December 2026 flood (3 satellite dates, not used in training) | Two-branch network found 143 of 202 flooded village-dates, with 187 false alarms (macro-F1 0.554, highest of the 8 models) |
| Bi-LSTM river discharge (modelled), test 2024+ | NSE 0.91 / 0.79 / 0.69 at 1 / 2 / 3 days; persistence 0.90 / 0.73 / 0.58 |
| Bi-LSTM discharge, leave-one-town-out | Day-1 NSE 0.88–0.92 on the unseen town |
| Bi-LSTM daily rainfall, test 2024+ | NSE 0.07 at day 1, about the same as climatology (0.08) |
| Monthly CHIRPS Random Forest, 2023–2026 test | MAE 77.2 mm vs 77.3 mm for the same-month-last-year baseline |

Full numbers: `experiments/*/metrics.json`.

## Changes from the proposal

- **No synthetic data.** The Kaggle dataset named in the proposal marks every row
  as synthetic, so it was removed and replaced with the sources above.
- **Severity** is defined by how often a place was seen flooded, not by flooded
  area in square metres (Table 4).
- **Dynamic data.** No Department of Meteorology, Irrigation Department or
  Disaster Management Centre records were obtained. CHIRPS daily rainfall is
  used for rainfall, and GloFAS modelled discharge stands in for water level.
- **Lead times.** 1–3 days, as proposed.
- **Basin.** No basin boundary was available; six towns represent the three
  districts.
- **Python 3.12** instead of 3.10.

## Limitations

See `data/real/DATA_CARD.md`: radar sees flooding only every 6–12 days and not
under dense vegetation or in towns; severity means flood frequency, not depth or
damage.

## Other folders

- `core/` — data, evaluation and dashboard helpers.
- `experiments/` — saved models, metrics and figures.
- `audit_output/` — earlier audit reports, written before the move to real data.
