# FloodGuard — Comprehensive Project vs. Proposal Analysis

> **Old record, 30 November 2026.** It describes the first version, on synthetic data. Since then the
> data was replaced with real data, the deep-learning and hybrid models were built, and the live
> early warning was added. Current state: [README](../README.md) and [viva notes](VIVA_NOTES.md).

Reference: `AI_Flood_Severity_Classification_Research_Proposal.pdf` (InnovateNexus, ICST,
8-week HDIT project). Analysis performed against the live repository state.

## 1. Project–Proposal Alignment

**Aligned (delivered):**
- Eastern Sri Lanka focus (Ampara, Batticaloa, Trincomalee) — six named towns with
  real coordinates.
- LightGBM baseline classifier on the Eastern dataset, with SHAP summary PNG.
- Severity thresholds Low/Medium/High from `inundation_area_sqm`.
- Explainability intent (feature importance shown; SHAP PNG served).
- Evaluation metrics (Accuracy, Precision, Recall, F1, AUC, Kappa, CSI, confusion
  matrix, ROC curve, per-class report).
- Spatial hold-out transferability test (train 2 districts, test the third).
- Class-imbalance handling (class_weight balanced variant available; recall reported).
- Interactive dashboard with hazard map, forecast/scenario viewer, SHAP-plot viewer.
- Honesty/ethics: no official-warning claims, synthetic data labelled, placeholders
  flagged.

**Diverged (deliberately, with user approval):**
- Stack: proposal says Streamlit + TensorFlow/Keras; delivered React + FastAPI + no DL
  (project rule "no TensorFlow"; user approved React/FastAPI).
- Model inputs: proposal's base idea is Kurugama et al. (GIS spatial susceptibility,
  ~12 conditioning factors). Delivered first a 12-feature model, then pivoted to a
  **rainfall-only** model (2 inputs) per a later user request. The 12-feature
  reference metrics (0.929/0.679/0.434/0.529/0.944/0.493) are retained as the
  "reference run" for comparison.
- Severity: proposal targets Low/Moderate/Major/High/Critical; data has only Low/High,
  so Medium is never produced (documented honestly).
- Dashboard is React, not Streamlit (NFR-03 modularity still satisfied).

**Not aligned (missing):**
- ANN (13-64-32-16-3), LSTM/Bi-LSTM, hybrid stacking ensemble, Transformer — not
  built (blocked by: no temporal columns in the CSV, no DL framework installed,
  and the 8-week scope). Listed under "Planned / future work" in the UI.
- Temporal hold-out (FR-14) and forecasting metrics RMSE/MAE/NSE (FR-12) — N/A
  because there is no time series.
- VIF multicollinearity check (FR-06) — not done.
- Additional baselines: logistic regression, Random Forest, XGBoost (FR-07) — only
  LightGBM delivered.
- SHAP + partial-dependence as interactive analysis (FR-15/16) — only a static PNG.
- Hazard map from model-derived severity zones (FR-17) — map shows risk-index overlay,
  not model severity zones.
- Results export CSV/PNG (FR-20) — not done.
- ANN/water-depth regression (steps 7-8) — blocked, documented.

## 2. Completed Features (working, verified)

- Backend: 11 endpoints (config, dashboard, predict, metrics, feature-importance,
  district-summary, shelters, presets, methodology, current-conditions, risk-matrix,
  spatial-eval) + /static PNG whitelist + SPA fallback. 85 pytest tests pass.
- Frontend: 3 routes (/, /methodology, #predict on home), 14 components, ocean theme,
  glassmorphism, responsive 1440/768/390, WCAG AA (a11y checker 0 failures).
- Predict: rainfall-only auto-predict with debounce, presets, unseen/missing handling.
- Risk index: YAML-driven heuristic, 6 towns x 5 scenarios, factor breakdown, matrix.
- Open-Meteo integration: current rainfall + GloFAS discharge, no key.
- CHIRPS-2.0 monthly download: 132/132 files, 1.83 GB.
- Verification: pytest 85 passed, a11y PASSED, ui_checks ALL PASSED, 6 screenshots.

## 3. Missing or Incomplete Features

- Deep learning stack (ANN, LSTM/Bi-LSTM, hybrid, Transformer) — not built.
- Temporal data + forecasting metrics — no time columns in dataset.
- VIF multicollinearity check (FR-06).
- Extra baselines (logistic regression, Random Forest, XGBoost) (FR-07).
- Interactive SHAP + PDP viewers (FR-15/16).
- Model-derived severity hazard map (FR-17).
- Results export (FR-20).
- Medium severity class (no data).
- Results export (FR-20).

## 4. Unnecessary Components

- `flood_project/` — teammate's duplicate prototype. Contains its own backend,
  frontend, scripts, data, node_modules. Can be archived/deleted; its two useful
  pieces (OpenWeather endpoint, factor breakdown) have been ported and improved.
- `graphify-out/` — generated cache (optional, removable).
- `requirements.txt` (root) lists `requests`-era deps; backend uses `httpx`. `requests`
  is unused in our code (only teammate's). Could be removed.
- `flood.jpg` in project root (also in frontend/public and dist) — root copy is the
  source; keep one.
- `step7_water_depth_regression.py`, `step8_ann_water_depth.py` — blocked, but they
  are original scripts; per brief, do not modify/delete.

## 5. Required Improvements

- Add logistic regression + Random Forest baselines (scikit-learn already installed)
  for FR-07; XGBoost needs a package (ask first).
- Add VIF check (statsmodels or pure numpy) for FR-06.
- Add SHAP analysis (shap package) for FR-15/16 — ask before installing.
- Add results export endpoint (CSV/PNG) for FR-20.
- Update methodology page narrative to reflect rainfall-only model (currently still
  mentions 12 inputs in places).
- Consider caching the model's first-load (already trains on first request).

## 6. Features to Add (essential vs optional)

Essential (to satisfy proposal):
- None strictly essential beyond what's delivered for a demo; the proposal's DL
  components require temporal data that doesn't exist.

Optional enhancements:
- Irrigation Department real-time gauge panel (true live telemetry).
- CHIRPS rainfall integration into the scenario engine (data downloaded, not used).
- Results export (FR-20).
- SHAP/PDP interactive viewer.

## 7. Testing and Bug Identification

Tests run (latest):
- pytest: 85 passed.
- a11y_check.py: PASSED (0 failures, 3 pages x 3 widths).
- ui_checks.py: ALL UI CHECKS PASSED.
- screenshots.py: 6 PNGs regenerated.

Bugs found and fixed during this work:
- Hero banned wording ("Real-time insights", "Explore Live Map") — fixed.
- Contrast failures (Sample Data pill, hero card, coral text, Leaflet attribution) — fixed.
- Methodology page crash (`f1_score` vs `f1-score` key, `config is not defined`) — fixed.
- spa_fallback serving index.html for /flood.jpg (image not loading) — fixed.
- ui_checks stale /predict references — fixed.

No open bugs identified. Security: CORS is `*` (demo, documented); no secrets; /static
whitelist prevents file leaks; path traversal guarded in spa_fallback.

## 8. Code Quality and Structure

- Architecture: clean separation core/ (data, model, risk_index, shelters),
  backend/ (app, schemas, weather), frontend/ (pages, components, hooks), tests/,
  scripts/. Satisfies NFR-03.
- Reproducibility: random_state=42 everywhere; artifacts auto-generated. NFR-05 met.
- Cross-platform: Python + Node, runs on Windows (verified), should run on Mac/Linux.
  NFR-09 met.
- Inline docs: docstrings present in core/ and backend/. NFR-08 mostly met.
- Missing: frontend unit tests; TypeScript; a VIF/SHAP analysis beyond static PNG.

## 9. Final Recommendations

Keep: core library, FastAPI backend, React dashboard, honesty rules, verification
scripts, Open-Meteo integration, CHIRPS download.

Remove (optional): `flood_project/` (archived), `graphify-out/` cache, unused
`requests` dependency.

Modify: methodology narrative to reflect rainfall-only model; add VIF; add extra
baselines; add SHAP/PDP viewer; add results export.

Add (if scope allows): Irrigation Dept gauge panel, CHIRPS integration, SHAP viewer.

## 10. Final Project Completion Summary

Current status: The FloodGuard demo is fully functional, tested, and verified. The
core deliverables (LightGBM baseline, risk index, dashboard, predictions, metrics,
explainability PNGs, hazard map) are complete and aligned with the proposal's intent,
with documented divergences (React instead of Streamlit, no DL stack due to no
temporal data and no TensorFlow, rainfall-only model per a later pivot). All 85 tests
pass; a11y and UI checks pass. Remaining work is optional enhancement (extra baselines,
VIF, SHAP viewer, results export, real gauge feeds, CHIRPS integration) and the
proposal's DL components which are blocked by data availability.
