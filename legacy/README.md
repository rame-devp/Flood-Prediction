# Legacy files (kept for the record, not used by the current project)

- `flood_project/` — the first prototype (older React app, a 4-feature LightGBM
  pickle, and a duplicate copy of the 25,000-row synthetic CSV).
- `step7_water_depth_regression.py`, `step8_ann_water_depth.py` — attempts to
  predict water depth. The dataset has no depth column (`inundation_area_sqm`
  is an area), so these could never run correctly. The proposal's ANN is a
  severity classifier; it now lives in `scripts/train_spatial_severity.py`.
- `test_model.py` — an early one-off check of the Eastern filter.

Moved here on 2026-11-01 during the proposal-alignment update.
- `frontend_before_storm_gate_2026-11-02/` — the React site's `src/`, `public/`
  and `index.html` before the Storm gate redesign. To go back, copy these over
  `frontend/` and run `npm run build`.
