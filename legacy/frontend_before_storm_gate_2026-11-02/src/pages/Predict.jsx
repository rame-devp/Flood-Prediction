import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";

const FIELD_LABELS = {
  rainfall_7d_mm: "Rainfall, 7 days (mm)",
  monthly_rainfall_mm: "Monthly rainfall (mm)",
};

const NUMERIC_ORDER = ["rainfall_7d_mm", "monthly_rainfall_mm"];

const INITIAL_FEATURES = {
  rainfall_7d_mm: 120,
  monthly_rainfall_mm: 240,
};

/** /predict - score one record with the trained LightGBM model. */
export default function Predict({ config }) {
  const [bounds, setBounds] = useState(null);
  const [presets, setPresets] = useState([]);
  const [values, setValues] = useState({});
  const [result, setResult] = useState(null);
  const [recallEvidence, setRecallEvidence] = useState(null);
  const [location, setLocation] = useState(
    config?.default_location || config?.locations?.[0] || ""
  );
  const [currentRainfallInfo, setCurrentRainfallInfo] = useState(null);
  const [chirpsForecast, setChirpsForecast] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [currentBusy, setCurrentBusy] = useState(false);
  const [forecastBusy, setForecastBusy] = useState(false);
  const skipNextAutoPredict = useRef(false);

  useEffect(() => {
    if (config?.default_location) setLocation(config.default_location);
  }, [config?.default_location]);

  // Load input ranges from the CSV (via /api/config) and the presets.
  useEffect(() => {
    let cancelled = false;
    api
      .config()
      .then((data) => {
        if (cancelled) return;
        setBounds(data.feature_bounds);
        const numeric = data.feature_bounds.numeric;
        const defaults = {};
        NUMERIC_ORDER.forEach((key) => {
          defaults[key] = Math.round(numeric[key].median * 1000) / 1000;
        });
        setValues(defaults);
      })
      .catch((err) => !cancelled && setError(err.message));

    api
      .metrics()
      .then((payload) => {
        if (cancelled) return;
        const confusion = payload.metrics.confusion_matrix;
        setRecallEvidence({
          recall: payload.metrics.recall,
          missed: confusion[1][0],
          actualFloods: confusion[1][0] + confusion[1][1],
        });
      })
      .catch((err) => !cancelled && setError(err.message));

    // Presets come straight from real CSV rows via the API.
    api
      .presets()
      .then((payload) => !cancelled && setPresets(payload.presets || []))
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, []);

  const canSubmit = useMemo(
    () => Object.keys(FIELD_LABELS).every((key) => values[key] !== undefined && values[key] !== ""),
    [values]
  );

  function update(key, raw, isNumeric) {
    setCurrentRainfallInfo(null);
    setValues((current) => ({
      ...current,
      [key]: isNumeric ? (raw === "" ? "" : Number(raw)) : raw,
    }));
  }

  const debounceRef = useRef(null);

  async function runPredict(inputs) {
    setBusy(true);
    setError(null);
    try {
      const response = await api.predict(inputs);
      setResult(response);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

    // Auto-predict: score whenever the inputs change (debounced).
  useEffect(() => {
    if (!canSubmit) return;
    if (debounceRef.current) clearTimeout(debounceRef.current);
    if (skipNextAutoPredict.current) {
      skipNextAutoPredict.current = false;
      return;
    }
    debounceRef.current = setTimeout(() => {
      runPredict(values);
    }, 500);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [values, canSubmit]);

  function applyPreset(preset) {
    setCurrentRainfallInfo(null);
    setValues({ ...preset.inputs });
    setError(null);
  }

  async function predictFromCurrentRainfall() {
    if (!location) return;
    setCurrentBusy(true);
    setError(null);
    setCurrentRainfallInfo(null);
    setResult(null);
    setChirpsForecast(null);
    try {
      const response = await api.predictCurrent(location);
      skipNextAutoPredict.current = true;
      setValues({
        rainfall_7d_mm: response.rainfall_7d_mm,
        monthly_rainfall_mm: response.rainfall_30d_mm,
      });
      setCurrentRainfallInfo(response);
      setResult(response);
    } catch (err) {
      setError(err.message);
    } finally {
      setCurrentBusy(false);
    }
  }

  async function loadChirpsForecast() {
    if (!location) return;
    setForecastBusy(true);
    setError(null);
    try {
      setChirpsForecast(await api.chirpsForecast(location));
    } catch (err) {
      setError(err.message);
    } finally {
      setForecastBusy(false);
    }
  }

  return (
    <>
      <section id="predict" className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6">
        <p className="text-sm text-muted">
          <Link to="/" className="text-navy underline hover:text-teal">
            Home
          </Link>{" "}
          / Predict
        </p>

        <h2 className="mt-3 text-3xl font-bold text-navy">
          Predict flood occurrence
        </h2>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink">
          Enter the two rainfall inputs to score the trained LightGBM model
          (70/30 stratified split, random_state=42). The displayed CSV ranges
          describe the synthetic training data; observed-weather inputs may
          fall outside those ranges and are not rejected for that reason.
        </p>

        {/* Recall warning - always visible */}
        <div
          role="note"
          className="mt-5 max-w-3xl rounded-xl border border-alert-urgent/50 bg-[#FDEEEC] px-4 py-3 text-sm text-[#8f2f27]"
        >
          <strong>Model warning:</strong>{" "}
          {recallEvidence ? (
            <>
              held-out recall is <strong>{recallEvidence.recall.toFixed(2)}</strong>
              {" "}— the saved test result missed {recallEvidence.missed} of{" "}
              {recallEvidence.actualFloods} flood cases.
            </>
          ) : (
            "Loading the saved held-out recall…"
          )}{" "}
          A low score does not guarantee no flooding. Research prototype on
          synthetic data; not an early-warning tool.
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[1.4fr_1fr]">
          {/* ---------------- Form ---------------- */}
          <div className="card p-6">
            <div className="mb-6 rounded-xl border border-map-border bg-panel p-4">
              <label className="block text-sm font-medium text-ink" htmlFor="rainfall-location">
                Eastern Sri Lanka demo location
              </label>
              <div className="mt-2 flex flex-wrap gap-2">
                <select
                  id="rainfall-location"
                  value={location}
                  onChange={(event) => {
                    setLocation(event.target.value);
                    setCurrentRainfallInfo(null);
                    setChirpsForecast(null);
                    setResult(null);
                  }}
                  className="min-w-48 flex-1 rounded-xl border border-map-border bg-white px-3 py-2.5 text-sm"
                >
                  {(config?.locations || []).map((town) => (
                    <option key={town} value={town}>{town}</option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={predictFromCurrentRainfall}
                  disabled={!location || currentBusy}
                  className="rounded-xl bg-navy px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-60"
                >
                  {currentBusy ? "Loading observed rainfall…" : "Use current rainfall"}
                </button>
              </div>
              <p className="mt-2 text-xs leading-5 text-muted">
                Fetches Open-Meteo observed rainfall and scores it with the existing
                synthetic-data flood-occurrence model. The rolling 30-day total is
                used as a proxy for its monthly-rainfall input.
              </p>
              <div className="mt-4 border-t border-map-border pt-4">
                <button
                  type="button"
                  onClick={loadChirpsForecast}
                  disabled={!location || forecastBusy}
                  className="rounded-xl border border-navy px-4 py-2 text-sm font-semibold text-navy disabled:opacity-60"
                >
                  {forecastBusy ? "Loading CHIRPS forecast…" : "Load CHIRPS rainfall forecast"}
                </button>
                {chirpsForecast && (
                  <div className="mt-3 rounded-lg bg-white p-3 text-xs leading-5 text-ink" aria-live="polite">
                    <p className="font-semibold text-navy">
                      {chirpsForecast.location}: {chirpsForecast.forecast_rainfall_mm.toFixed(1)} mm for{" "}
                      {chirpsForecast.forecast_month}
                    </p>
                    <p>{chirpsForecast.notice}</p>
                    <p className="mt-1 font-semibold text-alert-urgent-ink">
                      {chirpsForecast.data_status}. CHIRPS archive through{" "}
                      {chirpsForecast.last_observed_month}; this is not current rainfall.
                    </p>
                    <p className="mt-1">
                      Temporal holdout MAE: {chirpsForecast.validation.model_mae_mm} mm
                      {" "}vs seasonal-naive {chirpsForecast.validation.seasonal_naive_lag12_mae_mm} mm.
                      {" "}The active flood model does not use CHIRPS.
                    </p>
                    <p className="mt-1 font-semibold text-alert-urgent-ink">
                      {chirpsForecast.validation_note}
                    </p>
                  </div>
                )}
              </div>
            </div>
            <fieldset>
              <legend className="text-sm font-semibold uppercase tracking-wide text-navy">
                Rainfall inputs (2)
              </legend>

              {/* Presets */}
              <div className="mt-4">
                <p className="text-xs font-medium text-muted">
                  Preset examples from real rows in the CSV:
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  {presets.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => applyPreset(preset)}
                      className="rounded-full border border-map-border bg-panel px-3 py-1.5 text-xs font-semibold text-navy transition hover:bg-teal/40"
                      title={`Record ${preset.record_id} (${preset.district}) - actual flood occurrence: ${preset.actual_flood_occurrence}`}
                    >
                      {preset.label}
                    </button>
                  ))}
                  {presets.length === 0 && (
                    <span className="text-xs text-muted">Loading presets…</span>
                  )}
                </div>
              </div>

              <div className="mt-5 grid gap-4 sm:grid-cols-2">
                {NUMERIC_ORDER.map((key) => {
                  const info = bounds?.numeric?.[key];
                  return (
                    <label key={key} className="block text-sm">
                      <span className="font-medium text-ink">
                        {FIELD_LABELS[key]}
                      </span>
                      <input
                        type="number"
                        step="any"
                        value={values[key] ?? ""}
                        onChange={(e) => update(key, e.target.value, true)}
                        required
                        className="mt-1.5 w-full rounded-xl border border-map-border bg-white px-3 py-2.5 text-sm focus:border-teal"
                      />
                      <span className="mt-1 block text-[11px] text-muted">
                        {info
                          ? `CSV range ${info.min} – ${info.max} · default ${info.median}`
                          : "loading CSV range…"}
                      </span>
                    </label>
                  );
                })}
              </div>

            </fieldset>
          </div>

          {/* ---------------- Result ---------------- */}
          <div className="space-y-4">
            <div className="card p-6" aria-live="polite">
              <h2 className="text-sm font-semibold uppercase tracking-wide text-navy">
                Result
              </h2>

              {error && (
                <p role="alert" className="mt-3 text-sm text-alert-urgent-ink">
                  {error}
                </p>
              )}

              {!result && !error && (
                <p className="mt-3 text-sm text-muted">
                  {busy
                    ? "Scoring…"
                    : "Adjust the inputs (or pick a preset) — the result updates automatically."}
                </p>
              )}

              {result && (
                <div className="mt-4">
                  {currentRainfallInfo && (
                    <div className="mb-4 rounded-lg bg-panel p-3 text-xs leading-5 text-ink">
                      <p className="font-semibold text-navy">
                        Current observed rainfall: {currentRainfallInfo.location}
                      </p>
                      <p>Open-Meteo observation time: {currentRainfallInfo.observation_time_local}</p>
                      <p>
                        Current: {currentRainfallInfo.current_rainfall_mm} mm ·
                        7-day: {currentRainfallInfo.rainfall_7d_mm.toFixed(1)} mm ·
                        rolling 30-day: {currentRainfallInfo.rainfall_30d_mm.toFixed(1)} mm
                      </p>
                      <p>{currentRainfallInfo.rainfall_source}. {currentRainfallInfo.rainfall_note}</p>
                      <p className="mt-1 font-semibold text-alert-urgent-ink">
                        This is a synthetic-label research score, not a validated local flood warning.
                      </p>
                    </div>
                  )}
                  <div className="flex items-center justify-between">
                    <span className="text-sm text-muted">Flood probability</span>
                    <span className="text-3xl font-bold text-navy">
                      {(result.probability * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div
                    className="mt-2 h-3 w-full overflow-hidden rounded-full bg-panel"
                    role="img"
                    aria-label={`Flood probability ${(result.probability * 100).toFixed(1)} percent`}
                  >
                    <div
                      className={`h-full rounded-full ${
                        result.predicted_class === "Yes"
                          ? "bg-alert-urgent"
                          : "bg-teal"
                      }`}
                      style={{ width: `${Math.round(result.probability * 100)}%` }}
                    />
                  </div>

                  {/* Low / High severity badge */}
                  <div className="mt-4 flex items-center justify-between rounded-xl bg-panel p-3">
                    <span className="text-sm text-ink">Severity class</span>
                    <span
                      className={`rounded-full px-4 py-1.5 text-sm font-bold ${
                        result.predicted_class === "Yes"
                          ? "bg-alert-urgent-ink text-white"
                          : "bg-teal text-navy"
                      }`}
                    >
                      {result.predicted_class === "Yes" ? "High" : "Low"}
                    </span>
                  </div>

                  <p className="mt-2 text-[11px] leading-4 text-muted">
                    Binary output of the flood-occurrence model, shown as Low /
                    High severity. Because the data contains no Medium rows,
                    This is a display-only proxy; the current binary model does
                    not predict severity or a Medium class.
                  </p>

                  <p className="mt-3 text-xs font-semibold text-navy">
                    {result.predicted_label} (threshold {result.threshold})
                  </p>

                  {result.unseen_categories.length > 0 && (
                    <p className="mt-3 rounded-lg bg-[#FDF6E7] px-3 py-2 text-[11px] text-[#8a5a10]">
                      Unseen category handled:{" "}
                      {result.unseen_categories.join(", ")} (encoded as zeros)
                    </p>
                  )}
                  {result.missing_inputs.length > 0 && (
                    <p className="mt-2 rounded-lg bg-[#FDF6E7] px-3 py-2 text-[11px] text-[#8a5a10]">
                      Missing inputs treated as 0:{" "}
                      {result.missing_inputs.join(", ")}
                    </p>
                  )}

                  <p className="mt-4 border-t border-panel pt-3 text-[11px] leading-4 text-alert-urgent-ink">
                    {result.recall_warning}
                  </p>
                </div>
              )}
            </div>

            <div className="rounded-2xl bg-panel p-5 text-xs leading-5 text-ink">
              <p className="font-semibold text-navy">Honesty note</p>
              <p className="mt-1">
                This page runs the same model as the methodology page: LightGBM,
                n_estimators=250, learning_rate=0.05, random_state=42, on
                synthetic data only.
              </p>
              <Link
                to="/methodology"
                className="mt-2 inline-block font-semibold text-navy underline hover:text-teal"
              >
                See full methodology and metrics →
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
