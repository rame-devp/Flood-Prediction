# Flood-hazard project audit

**Audit date:** 26 October 2026  
**Project:** AI-Based Flood Hazard Detection and Severity Classification in
Eastern Sri Lanka  
**Overall assessment:** Conditionally ready as a clearly labelled software
prototype; not ready to claim a validated real-world flood prediction,
severity-classification, or hybrid spatial-temporal system.

This report supersedes earlier audit statements about the active interface
where those statements describe React as the root application. The root launch
path now starts Streamlit. The older React/FastAPI projects remain in the
workspace as inactive legacy trees.

**Superseded status note (27 October 2026):** The root React/FastAPI dashboard
has since been restored as the default interface at the user's request.
Streamlit remains an alternate interface. For the current implementation,
proposal alignment, verified presentation figures, and updated status, see
[`FINAL_PROJECT_REPORT_2026-10-27.md`](./FINAL_PROJECT_REPORT_2026-10-27.md).

## 1. Executive findings

The proposal describes a locally calibrated system that combines spatial GIS
predictors with rainfall and river-level time series, classifies flood hazard
and severity, evaluates transfer across locations and time, and explains model
outputs. It specifies Python 3.10, scikit-learn, LightGBM/XGBoost,
TensorFlow/Keras, SHAP, Matplotlib/Seaborn, and a Streamlit dashboard.

The current root dashboard uses Streamlit, and its documented launcher is
`run.bat`. That aligns the dashboard framework with the proposal. It does **not**
mean the rest of the proposal has been implemented:

- The active saved classifier is LightGBM binary flood-occurrence
  classification using `rainfall_7d_mm` and `monthly_rainfall_mm`.
- All 3,022 Eastern rows are marked `is_synthetic=True`. Flood labels and
  associated measurements are not verified observations.
- The severity CSV contains 2,745 Low, **zero Medium**, and 277 High rows.
  These counts exactly mirror the binary No/Yes counts; the current data do not
  demonstrate independently verified three-class event severity.
- There is no active ANN severity model, LSTM/Bi-LSTM flood forecast, or hybrid
  fusion model.
- The scenario index is a team-defined heuristic with placeholder inputs. Its
  location chart is illustrative, not a GIS hazard map.
- CHIRPS work exists in separate experiments, but is not integrated into the
  active Streamlit classifier. The archived rainfall forecast is stale and
  performed worse than its seasonal-naive baseline on the reported hold-out.
- The active app does not use the proposal's Python 3.10 environment: the
  inspected project environment is Python 3.12.

**Recommended public status statement:**  
“The project currently demonstrates a Streamlit research prototype, a
synthetic-data LightGBM occurrence experiment, an illustrative scenario index,
and separate CHIRPS rainfall experiments. Real event/gauge validation, the
proposal's three-class severity model, ANN/LSTM branches, hybrid fusion, and
model-derived GIS hazard mapping remain incomplete.”

## 2. Audit scope and limits

Reviewed:

- The 61-page research proposal, including its objectives, proposed methods,
  technology section, functional requirements, and evaluation plan.
- The root Streamlit app, model/data/risk-index modules, backend API/weather
  code, data-processing scripts, test suite, requirements, launcher, and
  README.
- The nested `flood_project` prototype, its README, filtering/training scripts,
  API/service files, and tests.
- The supplied Eastern dataset, the root full dataset, the tagged nested full
  dataset, the derived severity dataset, saved metrics, and CHIRPS experiment
  metrics.

This is a source-and-artifact review, not a penetration test, external
validation of cited literature or data licences, or a pixel-by-pixel audit of
every CHIRPS raster. No Git repository/history is present, so change history
and authorship cannot be established from version control.

## 3. Workspace and project-structure findings

The workspace contains multiple distinct implementations:

1. **Root Streamlit research app:** `app.py`, `core/`, `backend/`, root
   datasets, and `run.bat`. The root `run.bat` launches Streamlit.
2. **Legacy root React/FastAPI UI:** `frontend/` and `backend/`. The backend
   still has model, weather, and scenario API routes, but it is not launched by
   the root `run.bat`.
3. **Separate nested prototype:** `flood_project/` has its own React frontend,
   FastAPI backend, risk-index implementation, dataset copy, generated outputs,
   and saved `lgbm_model.pkl`. Its README describes a different API, model,
   runtime, and startup procedure.

Having all three trees makes it easy to start or present the wrong version.
The nested full dataset is byte-identical to the root full dataset:
SHA-256 `e2fee570891a2ebe91b982799d92fcf1e8f557c7ceb9a8c1c868138c0cf114bd`.
The root and nested copies are duplicates, not independent evidence.

The earlier project-status description does not match this checkout in several
concrete respects: there is no root `run_pipeline.py`, `reports/` directory,
`data/processed/historical_flood_events.csv`, or district boundary shapefile.
The workspace has different scripts, model artifacts, experiments, and
`audit_output/` documents. Reconcile project presentations with files that
actually exist here.

## 4. Data audit

### 4.1 Tabular datasets

| File | Rows | Columns | Synthetic marker | Occurrence labels |
|---|---:|---:|---|---|
| `sri_lanka_flood_risk_dataset_25000.csv` | 25,000 | 32 | All 25,000 True | No 22,528; Yes 2,472 |
| `eastern_sl_flood_data.csv` | 3,022 | 32 | All 3,022 True | No 2,745; Yes 277 |
| `eastern_sl_severity_data.csv` | 3,022 | 33 | All 3,022 True | Low 2,745; Medium 0; High 277 |

Eastern district row counts are Ampara 994, Batticaloa 1,028, and Trincomalee
1,000. Record IDs are unique in the inspected datasets. The Eastern
`generation_date` range is 10 December 2023 to 8 December 2025, with 719
distinct dates. Because the records are marked synthetic, this field is not
evidence of observed event dates and cannot serve as a flood time series.

The nested full CSV named in the latest request is not a new dataset: it is the
same 25,000-row, 32-column file as the root copy. The Eastern source subset and
severity file are also entirely marked synthetic.

### 4.2 Labels, target meaning, and missingness

The derived severity labels reproduce the occurrence split exactly:
`No` corresponds to `Low`, and `Yes` corresponds to `High`; there are no
Medium examples. The active model predicts binary occurrence, not severity.
The label distribution therefore cannot support a claim that three-class
severity prediction has been trained or validated. The labels and inundation
areas are synthetic, so the binary classifier is also not evidence of
real-world flood occurrence.

In the Eastern CSV, 103 `electricity` values and 2,211
`reason_not_good_to_live` values are blank. These fields are not active model
inputs, but should be documented if the dataset is used for future analysis.
The full CSV has 18,172 blank `reason_not_good_to_live` values.

The proposal's area thresholds are Low below 100 sqm, Medium from 100 to
500 sqm inclusive, and High above 500 sqm. Applying a rule to synthetic area
values is label construction, not evidence that those values are observed
inundation or validated severity conventions for the selected basins.

### 4.3 Geographic and temporal fitness

No district shapefile or other GIS boundary file was found in the workspace.
The tabular coordinates have not been verified against district polygons.
As a simple plausibility check—not a substitute for an authoritative GIS
boundary—1,428 of the 3,022 Eastern rows fall outside the rough envelope
latitude 6.5–10.0 and longitude 80.5–82.5. The data are synthetic, so do not
use their coordinates to claim Eastern district coverage, train a spatial
model, or create a hazard map without spatial validation.

The current CSV has one synthetic generation date per row, not repeated,
observed rainfall/water-level sequences for locations. There is no verified
historical event inventory or aligned gauge time series in the active model
workflow.

### 4.4 CHIRPS data and experiments

The workspace contains 132 monthly CHIRPS files covering January 2015 through
December 2025. This is not coverage through 2026. Their presence does not make
the active classifier a CHIRPS model or a current flood-forecasting system.

Two separate experiments exist:

- **Synthetic-label CHIRPS classification:** samples monthly rainfall at
  synthetic coordinates, matching each row's synthetic `generation_date`
  month, then predicts the synthetic occurrence label. Of 3,022 rows, 938
  NoData rows were excluded; 1,458 rows trained and 626 were tested using a
  stratified random split, not a temporal or spatial hold-out. Test metrics:
  accuracy 0.8994, precision 0.3000, recall 0.0508, F1 0.0870, AUC 0.5245.
  This does not estimate real flood-prediction performance.
- **Monthly CHIRPS rainfall forecast:** a separate 12-lag Random Forest
  regression experiment uses six configured locations and a 2023–2025
  temporal hold-out. It predicts rainfall, not flood occurrence or severity.
  Test MAE is 84.040 mm versus 77.378 mm for seasonal-naive lag-12; test RMSE
  is 122.822 mm versus 108.910 mm for that baseline. It therefore does not
  outperform the stated baseline. The archived forecast is January 2026 from
  data ending December 2025 and is stale as of this audit date.

Neither experiment is the active Streamlit classifier. Do not describe their
rainfall as live/current, or the synthetic-label experiment as independent
flood-event validation.

## 5. Models and experimental evidence

### 5.1 Active occurrence model

The saved root model is a LightGBM binary classifier. It uses two inputs:
`rainfall_7d_mm` and `monthly_rainfall_mm`. It trains on a stratified random
70/30 split with `random_state=42`: 2,115 train rows and 907 test rows. The
persisted test metrics are:

| Metric | Value |
|---|---:|
| Accuracy | 0.9041 |
| Precision | 0.4688 |
| Recall | 0.3614 |
| F1 | 0.4082 |
| AUC | 0.8866 |
| Cohen's kappa | 0.3569 |
| CSI | 0.2564 |
| Confusion matrix (actual rows, predicted columns) | `[[790, 34], [53, 30]]` |

These scores are computed against synthetic labels. At the saved 0.5
threshold, the model misses 53 of 83 positive test rows. An all-negative
classifier would score 824/907 = 0.9085 accuracy on this test split, slightly
higher than the model's 0.9041. Accuracy alone is therefore not an adequate
success claim. None of these numbers establishes performance on real floods,
other districts, later seasons, or unseen events.

The code contains a three-district hold-out evaluator, but it still evaluates
on synthetic rows and does not establish geographic transfer for observed
conditions. The active classifier has no chronological test period, event
grouping, calibration analysis, confidence intervals, or comparison against
the proposal's full set of baselines.

### 5.2 Severity, deep learning, and legacy scripts

`step5_create_severity_target.py` derives area bins. The active model does not
train on that severity target. `step6_severity_classification.py` requests a
three-class model, but the available severity dataset has no Medium rows; its
three-class claim cannot be supported by the supplied labels.

`step7_water_depth_regression.py` correctly reports that the dataset has no
measured water-depth target. `step8_ann_water_depth.py` is consequently
blocked; it is an ANN water-depth regression attempt, not the proposal's ANN
severity classifier. No active LSTM/Bi-LSTM sequence model or hybrid
spatial-temporal fusion layer was found.

The root `step4_binary_classification_eastern.py` is a legacy 12-feature
experiment. It is not the saved active two-feature model. The existing static
SHAP script/image belongs to legacy analysis; SHAP is not present in the
inspected environment or active app. Current LightGBM split-count importance
is not SHAP or partial-dependence analysis.

## 6. Application and proposal technology alignment

### 6.1 Active application

The root `app.py` is now a Streamlit app with four sections: study overview,
model evidence, rainfall estimate, and data/methods. It uses pandas, Matplotlib,
Seaborn, scikit-learn utilities, and LightGBM. The root `run.bat` starts
Streamlit. This corrects the root dashboard framework mismatch identified
previously.

The scenario index shown in the app is produced separately by
`core/risk_index.py`. It is a weighted heuristic using placeholder thresholds,
water levels, and town baselines. The displayed points are illustrative
configured locations, not a spatial severity surface. The dashboard labels
the outputs as synthetic research-prototype evidence and not official warnings.

The active app was manually checked with Streamlit's `AppTest`: it rendered
without app exceptions, exposed the expected four tabs and model metrics, and
the running local server returned HTTP 200. A committed automated Streamlit
UI test is not present in the root test suite.

### 6.2 Proposal technology traceability

| Proposal technology | Current workspace status |
|---|---|
| Python 3.10 | Not the inspected runtime; project environment is Python 3.12. |
| Pandas and NumPy | Used by root data/model code. |
| Scikit-learn | Used for splitting and evaluation utilities; proposal baselines are incomplete. |
| LightGBM | Used by the active binary occurrence model. |
| XGBoost | Not installed or evidenced in the active model workflow. |
| TensorFlow/Keras | Not installed; no active ANN/LSTM model. |
| SHAP | Not installed in the inspected environment; only legacy SHAP artifacts/scripts exist. |
| Matplotlib and Seaborn | Used by the Streamlit dashboard and legacy analysis scripts. |
| Streamlit | Used by the root active dashboard and root launcher. |
| React/Vite | Remains in the root `frontend/` and separate `flood_project/`; inactive in root startup, but still present as legacy code. |
| FastAPI | Remains in root and nested backend trees and in root dependencies; root dashboard does not require it to run. |

Thus the current **dashboard technology** follows the proposal, but the
workspace as a whole is not yet a no-deviation implementation of the complete
proposal technology stack or methodology.

## 7. Proposal requirement traceability

| Requirement | Status | Audit note |
|---|---|---|
| FR-01 Spatial data ingestion | Partial | CSV district filtering exists; no verified GIS layers, boundary file, or observed spatial data. |
| FR-02 Rainfall, water-level, event data ingestion | Partial | CHIRPS experiments and contextual weather code exist; no verified gauge/event series in active training. |
| FR-03 Align by time and location | Not met | Synthetic generation dates are not event times; no aligned sequences. |
| FR-04 Preprocess spatial/dynamic predictors | Partial | Basic feature conversion/fill is implemented; proposal-scale spatial/time preprocessing is absent. |
| FR-05 Low/Medium/High target | Partial / not validated | Area bins are generated, but all rows are synthetic and Medium has zero rows. |
| FR-06 VIF | Not met | No VIF analysis found. |
| FR-07 Logistic Regression, Random Forest, LightGBM, XGBoost baselines | Partial | Active LightGBM only; proposal comparisons are missing. |
| FR-08 ANN severity model | Not met | No active ANN; current labels do not provide three represented classes. |
| FR-09 LSTM/Bi-LSTM forecasts | Not met | No active sequence model or aligned gauge series. |
| FR-10 Hybrid model/fusion | Not met | No spatial-temporal fusion or stacking model. |
| FR-11 Classification metrics | Partial | Binary metrics are stored for one synthetic-label model; no cross-model severity evaluation/calibration. |
| FR-12 Forecasting metrics | Partial | Separate CHIRPS rainfall regression reports MAE/RMSE; no LSTM rainfall/water-level or flood forecast is present, and its MAE/RMSE are worse than the seasonal-naive baseline. |
| FR-13 Spatial hold-out | Partial | District hold-out code exists; synthetic test data do not validate real geographic transfer. |
| FR-14 Temporal hold-out | Partial | CHIRPS rainfall regression has a temporal hold-out; no flood-occurrence/severity temporal evaluation. |
| FR-15 SHAP | Not met for active model | Legacy script/image is not current-model SHAP evidence. |
| FR-16 Partial dependence | Not met | No active PDP analysis found. |
| FR-17 Severity hazard map | Not met | Current location plot and scenario circles are illustrative heuristics. |
| FR-18 Dashboard | Partial | Streamlit dashboard is active; proposal forecast/SHAP viewers and verified hazard map are absent. |
| FR-19 User prediction inputs | Partial | Rainfall-only binary occurrence form exists, not full conditioning factors or a validated severity result. |
| FR-20 Export results | Not met | No active export workflow found. |
| NFR-01 Practical training time | Not assessed | No documented training-time target or benchmark. |
| NFR-02 Non-technical usability | Partial | Streamlit UI exists; formal user testing is not evidenced. |
| NFR-03 Modular design | Partial | Root modules are separated, but multiple competing legacy projects remain. |
| NFR-04 Open tools/data terms | Partial | Open-source tools are used; dataset provenance/licence for synthetic tabular data is unverified. |
| NFR-05 Reproducibility | Partial | Random seeds and saved metrics exist; environment is not fully locked and data provenance is unresolved. |
| NFR-06 Government data compliance | Not evidenced | No government event/gauge dataset is integrated. |
| NFR-07 Additional basins/features | Partial | Some modules are parameterized; only three synthetic district labels are used. |
| NFR-08 Documentation | Partial | Root README and app provide context; other READMEs and model comments describe stale implementations. |
| NFR-09 Windows/macOS/Linux | Partial | Windows launch was tested; cross-platform behavior is not verified. |
| NFR-10 Malformed inputs | Partial | Model/API validation exists; complete dashboard input and pipeline failure testing is not evidenced. |

## 8. Code quality, dependencies, and verification

- Root tests: **100 passed** on 26 October 2026.
- Nested prototype tests: **38 passed**.
- Streamlit `AppTest`: no application exceptions; expected tabs and metrics
  rendered.
- Local Streamlit HTTP check: **200 OK**.
- `pip check`: no broken requirements reported.
- `app.py` Python syntax compilation passed.

The tests support software behavior, not the scientific validity of the
synthetic dataset or model claims. The root tests do not automatically test the
Streamlit UI, model retraining reproducibility from a clean environment, real
CHIRPS-to-event alignment, GIS accuracy, or field performance.

The root requirements now include Streamlit, Matplotlib, and Seaborn. FastAPI
was upgraded to 0.162.0 to resolve compatibility with Streamlit's Starlette
requirement; the complete root test suite passed with the resulting
environment. The workspace still contains unused/legacy API and JavaScript
dependencies, while proposal packages for XGBoost, TensorFlow, and SHAP are
absent. The declared dashboard/runtime instructions use Python 3.12, not the
proposal's Python 3.10. Dependency versions are not comprehensively locked
across all packages and platforms.

## 9. Security and operational boundaries

This is a local-demo security review, not a penetration test. The existing
FastAPI code configures permissive CORS (`*`) for demo use; do not expose these
services publicly without restricting origins and reviewing the API. The nested
backend loads a pickle-based `joblib` model and catches broad model exceptions
while returning their text to callers. Only load trusted model artifacts and
avoid exposing that backend as a public service without hardening.

The active root Streamlit launcher is a local research dashboard. There is no
authentication, operational warning authority, monitoring, incident process,
or verified emergency data integration. Do not use its output for evacuation,
warning issuance, or other safety decisions.

## 10. Prioritized action plan

### P0 — Required before scientific claims

1. Establish the source, licence, and observed/synthetic status of every
   dataset. Obtain supervisor approval if the deliverable is being narrowed to
   a software-only prototype.
2. Acquire and verify event records, rainfall, gauge levels, study boundaries,
   and geospatial predictors for selected basins—or formally report which
   sources could not be obtained.
3. Replace synthetic labels as ground truth. Define event matching, negative
   evidence, severity thresholds, and the spatial/temporal evaluation protocol
   before retraining.
4. Correct or independently validate coordinates against official district
   geometries; do not use current synthetic points for maps or spatial
   evaluation.

### P1 — Required to meet the central proposal

1. Implement and compare the specified logistic regression, Random Forest,
   LightGBM, and XGBoost baselines where supported by validated data.
2. Build the ANN severity branch only after valid severity labels exist; build
   LSTM/Bi-LSTM only after chronologically aligned rainfall/water-level
   sequences and a fixed forecast horizon are available.
3. Implement leakage-safe spatial and temporal validation, then compare the
   individual branches with a documented hybrid/fusion model.
4. Add proposal evaluation metrics, calibration/error analysis, current-model
   SHAP/PDP, and a GIS-derived hazard map. Compare all models on the same
   held-out data.
5. Integrate only validated outputs into Streamlit; keep synthetic data and
   placeholder scenario indices visibly separated from model evidence.

### P2 — Reliability and handover

1. Keep one clearly identified supported launch path; label or archive the
   legacy React/FastAPI trees after confirming they are no longer required.
2. Reconcile the nested prototype README, root model docstrings, API
   descriptions, and generated audit documents with the current implementation.
3. Add an automated Streamlit app test and a documented clean-install/test
   procedure for the supported Python version.
4. Review the stale `0.43` fallback in `core/model.py`'s recall warning and
   other old reference-metric descriptions before using them in a presentation.
5. If any API is deployed beyond local demo use, restrict CORS, review error
   disclosure, protect model artifacts, and add deployment controls.

## 11. Final assessment

The project now has a working Streamlit interface matching the proposal's
dashboard framework and a passing software test suite. It is a useful
demonstration of the proposed research direction, not a completed flood
severity research system.

The decisive blocker is data validity: the supplied datasets are synthetic,
the severity labels contain no Medium examples, and the spatial/temporal
measurements are not verified against observed events. Consequently, current
model metrics—including high accuracy—must be reported only as results on
synthetic data. The proposal's defining contribution—integrated, locally
validated spatial and temporal flood occurrence/severity prediction—has not
yet been demonstrated.
