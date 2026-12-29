# FloodGuard: AI flood early warning for Eastern Sri Lanka

FloodGuard watches the rain over Ampara, Batticaloa and Trincomalee and names the villages where
flooding is expected today and in the next three days, with the chance. When rain starts, the AI
predicts again and sends an alert. Built by team InnovateNexus (HDIT), registered as *AI-Based Flood
Hazard Detection and Severity Classification in Eastern Sri Lanka: A Hybrid Spatial–Temporal Machine
Learning and Deep Learning Framework*.

> **Not an official warning.** Official warnings come from the Disaster Management Centre: call
> **117**. The data is observed by satellite, measured, or modelled from real weather; none of it is
> synthetic. Before anyone uses this system to decide about evacuation, the Disaster Management
> Centre must check and approve it (proposal Section 12.7).

[![Watch the film: FloodGuard explained in three minutes](docs/video/poster.jpg)](docs/video/FloodGuard.mp4)

**[Watch the film](docs/video/FloodGuard.mp4)** (3 minutes): what the live site shows, what each part does, and how it
was tested.

**[Short film for phones](docs/video/FloodGuard-vertical.mp4)** (90 seconds, vertical): the same story with the real map,
forecast and test results. The voice is an AI voice and the storm is an illustration. Music: "Silent Descent" by Eugenio
Mininni; music and sounds from [Mixkit](https://mixkit.co/license/).

![The site on 29 December 2026: the rain now and the days ahead](docs/screenshots/home.jpg)

## At a glance

| | |
|---|---|
| **What it does** | Measures the rain falling now, forecasts flooding for 764 villages (GN divisions), today and 3 days ahead, sends alerts, and shows each village's flood record since 2015 |
| **Runs by itself** | One double-click. A new rain picture every 10 minutes; a new forecast at the start, every 3 hours, every 30 minutes while it rains, and at once when rain starts |
| **AI model** | A hybrid: machine learning (LightGBM) averaged with deep learning (Bi-LSTM for the weather, dense layers for the land) |
| **Learned from** | 12 years of satellite flood pictures (to 22 December 2026), daily rain and river flow, 35 land factors |
| **How good** | 3 days ahead it warned 46% of flooded villages; 47% of its warnings were false alarms. In December 2026: 76% and 62% |
| **New to the project?** | [Start here](docs/VIVA_START_HERE.md), [team guide](docs/TEAM_GUIDE.md) (English and Tamil) and [viva notes](docs/VIVA_NOTES.md) |

## Run it (Windows)

**Double-click `start.bat`.** The first run installs what is missing (needs Python
3.12, Node.js and internet), then the browser opens at http://127.0.0.1:8000.
Keep the black window open; closing it stops the site.

Everything live starts by itself. The first forecast is ready about one to two and a half minutes after the start.
No API keys are needed. Without internet the site still opens and shows the last saved forecast,
with the time it was made.

To run it by hand instead, in PowerShell from the project folder:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

`.\run.bat` starts the Streamlit research dashboard.

## Alerts

![The rain in each district now, and the newest alerts, on 29 December 2026](docs/screenshots/rain-and-alerts.jpg)

After every forecast the system looks for what is new (`backend/alerts.py`): rain that has just started
in a district, with the AI's answer to it, and villages where flooding is newly expected. Rain has
started when at least 5% of a district's villages get 1 mm an hour or more, after 6 hours without that.
An alert usually comes about 25 minutes after the first rain, at the latest after about 40: up to 10 until
the next satellite picture, 15 to 20 until it arrives, and one to two for the forecast.

**On the site** new alerts pop up by themselves. **Turn on alerts** also sends browser notifications,
for the whole East or one district, while the page is open.

**On phones**, once the team has connected a Telegram channel. It takes about five minutes, once:

1. In Telegram, write `/newbot` to **@BotFather**, give the bot a name, and copy the token it answers with.
2. Make a new **private** channel for the team and the panel, and add the bot as an administrator.
   Then post any message in the channel.
3. In PowerShell, in the project folder, run the command below. It makes the file `.env`. Open it, write
   the token after `TELEGRAM_BOT_TOKEN=` and save.
4. Run the command again: it shows your channel's number. Write it after `TELEGRAM_CHAT=` and save.
5. Run it a third time: a test message arrives in the channel. From now on every alert does.

```powershell
.\.venv\Scripts\python.exe -m backend.alerts
```

The token is a password: `.env` stays on this computer and never goes to GitHub. Keep the channel
private until the Disaster Management Centre agrees to public alerts. Some networks, such as a campus
Wi-Fi with a strict firewall, block Telegram and the street map behind the villages. A phone hotspot
works.

## How a forecast is made

1. The site watches the rain and starts `scripts/live_forecast.py` by itself (`backend/forecast.py`).
2. `scripts/satellite_update.py` adds new Sentinel-1 flood pictures from Copernicus.
3. The last 30 days of rain and river flow, and the rain forecast, come from Open-Meteo. For the last
   8 days the rain is averaged with what the weather satellites measured (`core/rain.py`).
4. Both models look at every village and day (`core/hybrid.py`); their answers are averaged.
5. The result is the **chance** that at least 5% of the village's land goes under water. From 50%
   the site says **flooding expected**, from 25% **on alert**, below that **no flooding expected**.
   The **level** is the size of the flood: Medium 5–25% of the land, High 25% or more.
6. When the next satellite picture arrives, earlier forecasts are checked against it, and the
   score is shown on the site.

![The 3-day forecast on 27 December 2026](docs/screenshots/forecast.jpg)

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

**Does the rain measured by satellite help?** A little, for the next day. The floods of November–December
2025 and December 2026 were forecast again (13 satellite dates, 1,012 flooded villages) by models that
had learned only from the years before. In the evening, for the next day, false alarms fell from 413 to
351 and the floods caught from 555 to 534. Two and three days ahead it made no real difference. The site
uses it because it also sees rain that the weather model missed: at three weather stations, on 26 days of
December 2026, the satellites followed the rain gauges better (correlation 0.88 against 0.70).

The hybrid was chosen on 2019–2023, where it scored best. On these years LightGBM alone is just as
good: gaps of about 0.02 or less can be luck. Accuracy is left out on purpose: 97.5% of
the cases are dry, so a model that always says "no flood" would score 97.5%. All nine models:
`experiments/real_hybrid/model_comparison.csv`, or the site's **How it works** page.

## The 13 factors

The AI reads all 13 for every village, and the site shows their values when you click one.

| Factor | From | |
|---|---|---|
| Rain of the last 7 days, rain of the last 30 days | NOAA weather satellites and Open-Meteo | live |
| Past floods | Every Sentinel-1 flood picture since 2015 (Copernicus) | live |
| Elevation; drainage (height above the nearest stream, distance to it, wetness index) | Copernicus DEM | the land |
| Distance to river; roads (distance and density: no record of road quality exists) | OpenStreetMap | the land |
| Land cover, built-up area | ESA WorldCover | the land |
| Soil type | SoilGrids | the land |
| Plant cover (NDVI), surface water (NDWI) | Sentinel-2 | the land |
| Population density | WorldPop | the land |

It also reads river flow, the newest satellite pictures of the village and its neighbours, the time of
year, and more facts about the land, such as slope: 35 land factors in all.

![The 13 factors of one village, as the site shows them](docs/screenshots/factors.jpg)

## Who did what

**Team InnovateNexus:** the research question, the proposal, the choice of study
area and data sources, the requirement that all data be real (not synthetic),
the review and testing of the results, and the presentations.

## Data

| Data | Type | File |
|---|---|---|
| Copernicus GFM flood extent, 3,438 Sentinel-1 scenes, 2015–2026 | Satellite-observed (the flood labels) | `data/real/gfm_gn_observations.csv`, `data/real/gfm_gn_flood_events.csv` |
| Copernicus DEM, ESA WorldCover, WorldPop, SoilGrids, CHIRPS grids, Sentinel-2, OpenStreetMap | 35 factors per 100 m cell | `data/real/eastern_sl_real_training.csv` |
| NOAA Enterprise Rain Rate: rain every 10 minutes, 2 km, from weather satellites (Himawari over Sri Lanka) | Satellite-measured, live | `data/live/rain/` (last 8 days, not in git), `data/daily/satellite_daily_rainfall.csv` (two flood seasons, for the test) |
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
# 5. Test: does the rain measured by satellite help?
.\.venv\Scripts\python.exe scripts\check_measured_rain.py
```

| Proposal item | Where |
|---|---|
| Machine learning (LR, Random Forest, LightGBM, XGBoost) and ANN, hold-outs, SHAP | `scripts/train_real_severity.py` → `experiments/real_severity/` |
| Deep learning: LSTM / Bi-LSTM, temporal and leave-one-town-out hold-outs | `scripts/train_temporal_lstm.py` → `experiments/temporal_lstm/` |
| Hybrid spatial–temporal model | `scripts/train_real_hybrid.py` → `experiments/real_hybrid/` |
| Test of the rain measured by satellite | `scripts/check_measured_rain.py` → `experiments/measured_rain/` |
| Metrics | `core/evaluation.py` |
| Streamlit dashboard | `app.py` |
| Website, live rain, forecast and alerts | `backend/`, `frontend/`, `core/rain.py`, `scripts/live_forecast.py` |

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
  real-time rain and river data as future work (Section 18.2). That step is now built and running.
- **No longer labelled a research prototype**, as Section 12.7 planned, because it now runs live on real
  data. The rest of that section stands: every page says it is not an official warning, the error rates
  are published, and using it for evacuation needs checks and approval by the Disaster Management Centre.
- **No synthetic data.** The Kaggle dataset named in the proposal marks every row
  as synthetic, so it was removed and replaced with the sources above.
- **Severity** is defined by the share of a village's land under water (forecast) or by how often a
  place was seen flooded (map), not by flooded area in square metres (Table 4).
- **Hybrid.** The proposal's stacking model was built and tested; the average of LightGBM and the
  two-branch network scored higher.
- **Dynamic data.** No Department of Meteorology, Irrigation Department or
  Disaster Management Centre records were obtained. Rain comes from CHIRPS, Open-Meteo and weather
  satellites (NOAA), and GloFAS modelled discharge stands in for water level.
- **Lead times.** 1–3 days, as proposed.
- **Basin.** No basin boundary was available; six towns represent the three
  districts.
- **Python 3.12** instead of 3.10.
- **Overlapping factors (VIF, FR-06):** 8 of the 33 numeric land factors score above 10 (soil shares, slope and
  ruggedness, NDVI and NDWI, yearly rain). All were kept, because trees and regularised networks are little harmed by
  overlap. This check and the partial-dependence plots (FR-16) were made for the report; they are not part of the
  live system.

## Limitations

- Three days ahead it misses 54% of the village floods, and 47% of its warnings are false alarms.
- The radar sees a village only every 5–12 days, and not under dense vegetation or in towns, so 337
  of the 1,101 GN divisions get no forecast.
- It says how much land may be under water, not how deep.
- For the AI, a village has the rain and river flow of the nearest of six towns. Rain is measured by
  satellite or modelled, river flow is modelled; neither is a gauge reading.
- It watches only while the site runs on a computer with internet.
- Nobody has checked the forecasts in the field yet.

More: [data card](data/real/DATA_CARD.md).

## Other folders

- `core/` — data, evaluation, and the hybrid model shared by training and the live site.
- `experiments/` — saved models, metrics and figures.
- `audit_output/` — earlier audit reports, written before the move to real data.
