import { useEffect, useState } from "react";
import api from "../api.js";

const SCENARIO_COLORS = {
  Normal: "text-good",
  Moderate: "text-sky",
  Heavy: "text-warn",
  Extreme: "text-alert-urgent-ink",
  "Climate Change": "text-alert-urgent-ink",
};

export default function CurrentConditions({ location, onApplyScenario }) {
  const [state, setState] = useState({ loading: true, data: null, error: null, status: null });

  useEffect(() => {
    if (!location) return;
    let cancelled = false;
    setState({ loading: true, data: null, error: null, status: null });
    api
      .currentConditions(location)
      .then((data) => {
        if (!cancelled) {
          setState({ loading: false, data, error: null, status: 200 });
          if (onApplyScenario && data.current_scenario) {
            onApplyScenario(data.current_scenario);
          }
        }
      })
      .catch((err) => {
        if (!cancelled)
          setState({ loading: false, data: null, error: err.message, status: err.status || 0 });
      });
    return () => {
      cancelled = true;
    };
  }, [location]);

  return (
    <section className="card p-5">
      <div className="flex items-baseline justify-between gap-2">
        <h2 className="text-sm font-bold uppercase tracking-wide text-navy">
          Current conditions
        </h2>
        <span className="text-[11px] text-muted">Open-Meteo · model estimate, not gauge</span>
      </div>
      {state.loading && (
        <p role="status" className="mt-3 text-sm text-muted">Loading…</p>
      )}
      {state.error && (
        <p className="mt-3 text-xs text-muted">Unavailable: {state.error}</p>
      )}
      {state.data && (
        <div className="mt-3 space-y-3">
          <div>
            <div className="text-2xl font-bold text-navy">
              {state.data.current_rainfall_mm} mm
            </div>
            <p className="mt-1 text-xs text-muted">
              {state.data.location} · current rainfall, weather-model estimate (1 h)
            </p>
          </div>
          <div>
            <div className="text-2xl font-bold text-navy">
              {state.data.rainfall_7d_mm !== null
                ? `${state.data.rainfall_7d_mm.toFixed(1)} mm`
                : "—"}
            </div>
            <p className="mt-1 text-xs text-muted">
              7-day total (weather-model estimate) · classified as{" "}
              <span className={`font-semibold ${SCENARIO_COLORS[state.data.current_scenario] || "text-navy"}`}>
                {state.data.current_scenario || "—"}
              </span>
            </p>
            {state.data.current_scenario && onApplyScenario && (
              <button
                type="button"
                onClick={() => onApplyScenario(state.data.current_scenario)}
                className="mt-2 rounded-full border border-map-border bg-panel px-3 py-1.5 text-xs font-semibold text-navy transition hover:bg-teal/40"
              >
                Use this scenario on the dashboard
              </button>
            )}
          </div>
          <div>
            <div className="text-2xl font-bold text-navy">
              {state.data.river_discharge_m3s !== null
                ? `${state.data.river_discharge_m3s} m³/s`
                : "—"}
            </div>
            <p className="mt-1 text-xs text-muted">
              Forecast river discharge (GloFAS, ~5 km) ·{" "}
              {state.data.river_discharge_m3s === null ? "unavailable for this point" : "today"}
            </p>
          </div>
          <p className="rounded-lg bg-panel px-3 py-2 text-[11px] text-ink">
            {state.data.note}
          </p>
        </div>
      )}
    </section>
  );
}
