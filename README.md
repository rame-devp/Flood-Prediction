# FloodGuard: AI flood early warning for Eastern Sri Lanka

FloodGuard names the villages of Ampara, Batticaloa and Trincomalee where flooding is expected
today and in the next three days, with the chance. It is a research prototype by team InnovateNexus
(HDIT), registered as *AI-Based Flood Hazard Detection and Severity Classification in Eastern
Sri Lanka: A Hybrid Spatial–Temporal Machine Learning and Deep Learning Framework*.

> **Student prototype, not an official warning.** Official warnings come from the Disaster
> Management Centre: call **117**. The data is observed by satellite, measured, or modelled from
> real weather; none of it is synthetic. Using this in a real emergency would first need testing
> with, and approval from, the authorities (proposal Section 12.7).

![The 3-day forecast on 27 December 2026](docs/screenshots/forecast.jpg)

## At a glance

| | |
|---|---|
| **What it does** | Forecasts flooding for 764 villages (GN divisions), today and 3 days ahead, and shows each village's flood record since 2015 |
| **Runs by itself** | One double-click. New satellite pictures, rain, river flow and forecasts load every 3 hours |
| **AI model** | A hybrid: machine learning (LightGBM) averaged with deep learning (Bi-LSTM for the weather, dense layers for the land) |
| **Learned from** | 12 years of satellite flood pictures (to 22 December 2026), daily rain and river flow, 35 land factors |
| **How good** | 3 days ahead it warned 46% of flooded villages; 47% of its warnings were false alarms. In December 2026: 76% and 62% |
| **New to the project?** | [Team guide](docs/TEAM_GUIDE.md) (English and Tamil) and [viva notes](docs/VIVA_NOTES.md) |

## Run it (Windows)

**Double-click `start.bat`.** The first run installs what is missing (needs Python
3.12, Node.js and internet), then the browser opens at http://127.0.0.1:8000.
Keep the black window open; closing it stops the site.

The forecast makes itself: the first one is ready about a minute after the start, then a
new one follows every 3 hours. No API keys are needed. Without internet the site still opens
and shows the last saved forecast, with the time it was made.

To run it by hand instead, in PowerShell from the project folder:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

`.\run.bat` starts the Streamlit research dashboard.

## How a forecast is made

1. The site starts `scripts/live_forecast.py` by itself (`backend/forecast.py`).
2. `scripts/satellite_update.py` adds new Sentinel-1 flood pictures from Copernicus.
3. The last 30 days of rain and river flow, and the rain forecast, come from Open-Meteo.
4. Both models look at every village and day (`core/hybrid.py`); their answers are averaged.
5. The result is the **chance** that at least 5% of the village's land goes under water. From 50%
   the site says **flooding expected**, from 25% **on alert**, below that **no flooding expected**.
   The **level** is the size of the flood: Medium 5–25% of the land, High 25% or more.
6. When the next satellite picture arrives, earlier forecasts are checked against it, and the
   score is shown on the site.

![One village: is flooding expected, the level, the chance and what to do](docs/screenshots/village.jpg)

## How good is it?

Tested on every satellite picture from 31 January 2024 to 22 December 2026. Each year was
predicted by models that had learned only from the years before it, and each forecast used only
what was known on the day it would have been made, including the rain forecast published then.

Three days ahead:

- It expected flooding in 3 or more villages on 47 dates. On all 47 of them, 3 or more villages
  flooded (over all 160 dates it was 101).
- **Flooding expected** came true for 71% of the villages, **on alert** for 44%.
- 54% of its false alarms were near misses: a village within 5 km was flooded that day.
- It is only as good as the rain forecast. For 22 December 2026 it expected 72 flooded villages and
  20 of them flooded: the rain forecast had promised about 100 mm, and about 30 mm fell.

| Forecast made | Flooded villages caught | Warnings that were false alarms | December 2026: caught | December 2026: false alarms |
|---|---|---|---|---|
| 1 day ahead | 52% | 47% | 84% | 56% |
| 2 days ahead | 48% | 46% | 83% | 56% |
| 3 days ahead | 46% | 47% | 76% | 62% |
| Simple guess: nothing changes after the last picture | 39% | 64% | 50% | 57% |

The models compared on the same days (2024–2026), using the weather that really happened:

| Model | PR-AUC | CSI (flood) | AUC | Macro-F1 |
|---|---|---|---|---|
| **Hybrid: LightGBM + two-branch network** (used on the site) | 0.501 | 0.335 | 0.960 | 0.567 |
| LightGBM | 0.506 | 0.324 | 0.962 | 0.561 |
| Two-branch deep network | 0.455 | 0.308 | 0.952 | 0.536 |
| Stacked LightGBM + Bi-LSTM (the proposal's design) | 0.426 | 0.287 | 0.945 | 0.513 |
| Bi-LSTM on weather alone | 0.101 | 0.000 | 0.805 | 0.329 |
| Simple guess | 0.146 | 0.220 | 0.636 | 0.481 |

The hybrid was chosen on 2019–2023, where it scored best. On these years LightGBM alone is just as
good: gaps of about 0.02 or less can be luck. Accuracy is left out on purpose: 97.5% of
the cases are dry, so a model that always says "no flood" would score 97.5%. All nine models:
`experiments/real_hybrid/model_comparison.csv`, or the site's **How it works** page.

## Who did what

**Team InnovateNexus:** the research question, the proposal, the choice of study
area and data sources, the requirement that all data be real (not synthetic),
the review and testing of the results, and the presentations.

## Data

| Data | Type | File |
|---|---|---|
| Copernicus GFM flood extent, 3,438 Sentinel-1 scenes, 2015–2026 | Satellite-observed (the flood labels) | `data/real/gfm_gn_observations.csv`, `data/real/gfm_gn_flood_events.csv` |
| Copernicus DEM, ESA WorldCover, WorldPop, SoilGrids, CHIRPS grids, Sentinel-2, OpenStreetMap | 35 factors per 100 m cell | `data/real/eastern_sl_real_training.csv` |
| Open-Meteo daily rainfall, 6 towns, and the rain forecasts issued 1–3 days ahead since 2024 | **Weather-model estimates** | `data/daily/openmeteo_daily_rainfall.csv`, `data/daily/openmeteo_rain_forecasts.csv` |
| GloFAS daily river discharge, 6 towns and the Mahaweli at Manampitiya (Open-Meteo Flood API) | **Modelled** from real weather; stands in for gauge water level | `data/daily/glofas_daily_discharge.csv`, `data/daily/mahaweli_upstream_discharge.csv` |
| CHIRPS v2.0 daily rainfall, 6 towns (NASA SERVIR ClimateSERV) | Satellite + station | `data/daily/chirps_daily_rainfall.csv` |
| CHIRPS v2.0 monthly rainfall, 6 towns, Jan 2015 – latest month | Satellite + station | `data/chc/eastern_sri_lanka_chirps_monthly_*.csv` |

How the real dataset is built, and its limits: [data card](data/real/DATA_CARD.md).

The six towns are Batticaloa Town, Kattankudy (Batticaloa), Ampara Town,
Kalmunai (Ampara), Trincomalee Town and Kinniya (Trincomalee).

## Train everything again

Only needed to change the models. The trained ones are in the repository.

```powershell
# 1. Daily rainfall and discharge
.\.venv\Scripts\python.exe scripts\fetch_daily_hydrology.py
# 2. Flood labels and the 35 factors (scripts/real_data/s00 ... s07), then
.\.venv\Scripts\python.exe scripts\train_real_severity.py
.\.venv\Scripts\python.exe scripts\real_data\s08_web_export.py
# 3. LSTM and Bi-LSTM, 1-3 day forecasts of rain and river flow
.\.venv\Scripts\python.exe scripts\train_temporal_lstm.py
# 4. The early-warning hybrid
.\.venv\Scripts\python.exe scripts\train_real_hybrid.py
```

| Proposal item | Where |
|---|---|
| Machine learning (LR, Random Forest, LightGBM, XGBoost) and ANN, hold-outs, SHAP | `scripts/train_real_severity.py` → `experiments/real_severity/` |
| Deep learning: LSTM / Bi-LSTM, temporal and leave-one-town-out hold-outs | `scripts/train_temporal_lstm.py` → `experiments/temporal_lstm/` |
| Hybrid spatial–temporal model | `scripts/train_real_hybrid.py` → `experiments/real_hybrid/` |
| Metrics | `core/evaluation.py` |
| Streamlit dashboard | `app.py` |
| Website and live forecast | `backend/`, `frontend/`, `scripts/live_forecast.py` |

## Other results

| Component | Main result |
|---|---|
| How often a place floods (5 models, 30% of 10 km blocks held out) | Best macro-F1: LightGBM 0.666, Kappa 0.51, AUC 0.85 (Random Forest 0.653, XGBoost 0.639, ANN 0.633, LR 0.625). Leaving out a whole district, LightGBM macro-F1 0.53–0.59. Main drivers (SHAP): elevation, height above drainage, slope |
| Bi-LSTM river discharge (modelled), test 2024+ | NSE 0.91 / 0.79 / 0.69 at 1 / 2 / 3 days; persistence 0.90 / 0.73 / 0.58 |
| Bi-LSTM discharge, leave-one-town-out | Day-1 NSE 0.88–0.92 on the unseen town |
| Bi-LSTM daily rainfall, test 2024+ | NSE 0.07 at day 1, about the same as climatology (0.08), so the live forecast uses the weather service's rain forecast |
| Monthly CHIRPS Random Forest, 2023–2026 test | MAE 77.2 mm vs 77.3 mm for the same-month-last-year baseline |

Full numbers: `experiments/*/metrics.json`.

## Changes from the proposal

- **A live early warning.** The proposal aims at a dashboard "to support early-warning" and lists
  real-time rain and river data as future work (Section 18.2). That step is now built, still as a
  research prototype (Section 12.7).
- **No synthetic data.** The Kaggle dataset named in the proposal marks every row
  as synthetic, so it was removed and replaced with the sources above.
- **Severity** is defined by the share of a village's land under water (forecast) or by how often a
  place was seen flooded (map), not by flooded area in square metres (Table 4).
- **Hybrid.** The proposal's stacking model was built and tested; the average of LightGBM and the
  two-branch network scored higher.
- **Dynamic data.** No Department of Meteorology, Irrigation Department or
  Disaster Management Centre records were obtained. Rain comes from CHIRPS and Open-Meteo,
  and GloFAS modelled discharge stands in for water level.
- **Lead times.** 1–3 days, as proposed.
- **Basin.** No basin boundary was available; six towns represent the three
  districts.
- **Python 3.12** instead of 3.10.
- **Not done yet:** partial-dependence plots and the VIF check (FR-06).

## Limitations

- Three days ahead it misses 54% of the village floods, and 47% of its warnings are false alarms.
- The radar sees a village only every 5–12 days, and not under dense vegetation or in towns, so 337
  of the 1,101 GN divisions get no forecast.
- It says how much land may be under water, not how deep.
- Rain and river flow are model estimates for the nearest of six towns, not gauge readings.
- Nobody has checked the forecasts in the field yet.

More: [data card](data/real/DATA_CARD.md).

## Other folders

- `core/` — data, evaluation, and the hybrid model shared by training and the live site.
- `experiments/` — saved models, metrics and figures.
- `audit_output/` — earlier audit reports, written before the move to real data.
