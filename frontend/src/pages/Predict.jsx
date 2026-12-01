import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";

const FACTORS = [
  ["elevation_m", "Elevation", "m"],
  ["slope_deg", "Slope", "°"],
  ["hand_m", "Height above nearest drainage", "m"],
  ["distance_to_river_m", "Distance to river", "m"],
  ["rain_nem_mean_mm", "Oct–Jan monsoon rainfall", "mm"],
  ["rain_mean_annual_mm", "Annual rainfall", "mm"],
  ["built_up_pct", "Built-up area", "%"],
  ["population_density_per_km2", "Population density", "/km²"],
  ["distance_to_hospital_m", "Distance to hospital", "m"],
];

const pct = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);
const num = (v, digits = 1) =>
  v === null || v === undefined ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits });

function ShareBar({ label, low, medium, high }) {
  const parts = [
    ["Low", low, "bg-risk-low"],
    ["Medium", medium, "bg-risk-medium"],
    ["High", high, "bg-risk-high"],
  ];
  return (
    <div>
      <p className="text-xs font-medium text-muted">{label}</p>
      <div
        className="mt-1 flex h-3 w-full overflow-hidden rounded-full bg-panel"
        role="img"
        aria-label={`${label}: ${parts.map(([n, v]) => `${n} ${pct(v)}`).join(", ")}`}
      >
        {parts.map(([name, value, tone]) => (
          <span key={name} className={`h-full ${tone}`} style={{ width: `${(value || 0) * 100}%` }} />
        ))}
      </div>
      <p className="mt-1 text-[11px] text-muted">
        {parts.map(([name, value]) => `${name} ${pct(value)}`).join(" · ")}
      </p>
    </div>
  );
}

/** Check a place: real flood history and the real-data model for any GN division. */
export default function Predict({ config }) {
  const [places, setPlaces] = useState([]);
  const [query, setQuery] = useState("");
  const [place, setPlace] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [location, setLocation] = useState(config?.default_location || config?.locations?.[0] || "");
  const [chirpsForecast, setChirpsForecast] = useState(null);
  const [forecastBusy, setForecastBusy] = useState(false);

  useEffect(() => {
    if (config?.default_location) setLocation(config.default_location);
  }, [config?.default_location]);

  useEffect(() => {
    let cancelled = false;
    api
      .places()
      .then((payload) => !cancelled && setPlaces(payload.places || []))
      .catch((err) => !cancelled && setError(err.message));
    return () => {
      cancelled = true;
    };
  }, []);

  const matches = useMemo(() => {
    const term = query.trim().toLowerCase();
    if (term.length < 2) return [];
    return places
      .filter((p) => `${p.name} ${p.ds_division} ${p.district}`.toLowerCase().includes(term))
      .slice(0, 8);
  }, [query, places]);

  async function choose(gnId) {
    setBusy(true);
    setError(null);
    try {
      setPlace(await api.place(gnId));
      setQuery("");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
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
          / Check a place
        </p>

        <h2 className="mt-3 text-3xl font-bold text-navy">Check a place</h2>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink">
          Search any of the Grama Niladhari (GN) divisions in Ampara, Batticaloa
          and Trincomalee. You see how often satellites actually saw it flooded
          (Copernicus GFM, Sentinel-1, 2015–2026), what the model trained on that
          real record predicts, and the real factors behind it.
        </p>

        <div
          role="note"
          className="mt-5 max-w-3xl rounded-xl border border-alert-urgent/40 bg-danger-soft px-4 py-3 text-sm text-danger"
        >
          <strong>Read this first:</strong> severity here means how often a place
          floods, not how deep. Satellites pass every 6–12 days, so short floods
          can be missed. Research prototype; not an early-warning tool.
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_1.4fr]">
          {/* ---------------- Search ---------------- */}
          <div className="card p-6">
            <label className="block text-sm font-medium text-ink" htmlFor="place-search">
              GN division, DS division or district
            </label>
            <input
              id="place-search"
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder={places.length ? `Search ${places.length.toLocaleString()} GN divisions…` : "Loading places…"}
              className="mt-2 w-full field rounded-xl px-3 py-2.5 text-sm focus:border-teal"
              autoComplete="off"
            />
            {query.trim().length >= 2 && (
              <ul className="mt-3 space-y-1" aria-label="Matching places">
                {matches.map((p) => (
                  <li key={p.gn_id}>
                    <button
                      type="button"
                      onClick={() => choose(p.gn_id)}
                      className="w-full rounded-lg px-3 py-2 text-left text-sm text-ink hover:bg-panel"
                    >
                      <span className="font-semibold text-navy">{p.name}</span>
                      <span className="text-muted"> · {p.ds_division} · {p.district}</span>
                    </button>
                  </li>
                ))}
                {matches.length === 0 && (
                  <li className="px-3 py-2 text-xs text-muted">No GN division matches "{query}".</li>
                )}
              </ul>
            )}

            <div className="mt-6 border-t border-map-border pt-4">
              <label className="block text-sm font-medium text-ink" htmlFor="rainfall-location">
                Monthly rainfall outlook (CHIRPS) for a town
              </label>
              <div className="mt-2 flex flex-wrap gap-2">
                <select
                  id="rainfall-location"
                  value={location}
                  onChange={(event) => {
                    setLocation(event.target.value);
                    setChirpsForecast(null);
                  }}
                  className="min-w-48 flex-1 field rounded-xl px-3 py-2.5 text-sm"
                >
                  {(config?.locations || []).map((town) => (
                    <option key={town} value={town}>{town}</option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={loadChirpsForecast}
                  disabled={!location || forecastBusy}
                  className="rounded-xl border border-navy px-4 py-2 text-sm font-semibold text-navy disabled:opacity-60"
                >
                  {forecastBusy ? "Loading…" : "Load forecast"}
                </button>
              </div>
              {chirpsForecast && (
                <div className="mt-3 rounded-lg bg-white/5 p-3 text-xs leading-5 text-ink" aria-live="polite">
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
                  </p>
                  <p className="mt-1 font-semibold text-alert-urgent-ink">{chirpsForecast.validation_note}</p>
                </div>
              )}
            </div>
          </div>

          {/* ---------------- Result ---------------- */}
          <div className="card p-6" aria-live="polite">
            {error && (
              <p role="alert" className="text-sm text-alert-urgent-ink">
                {error}
              </p>
            )}
            {!place && !error && (
              <p className="text-sm text-muted">
                {busy ? "Loading…" : "Search for a place to see its real flood record."}
              </p>
            )}
            {place && (
              <div>
                <h3 className="text-2xl font-bold text-navy">{place.name}</h3>
                <p className="text-sm text-muted">
                  {place.ds_division} DS division · {place.district} district ·{" "}
                  {num(place.cells / 100, 1)} km² analysed
                </p>

                <div className="mt-5 grid gap-3 sm:grid-cols-3">
                  <div className="rounded-xl bg-panel p-3">
                    <p className="text-xs text-muted">Area ever seen flooded</p>
                    <p className="text-2xl font-bold text-navy">{pct(place.flooded_share)}</p>
                  </div>
                  <div className="rounded-xl bg-panel p-3">
                    <p className="text-xs text-muted">Average days flooded</p>
                    <p className="text-2xl font-bold text-navy">{num(place.mean_flood_days, 2)}</p>
                  </div>
                  <div className="rounded-xl bg-panel p-3">
                    <p className="text-xs text-muted">Model: flood probability</p>
                    <p className="text-2xl font-bold text-navy">{pct(place.p_flood)}</p>
                  </div>
                </div>

                <div className="mt-5 space-y-4">
                  <ShareBar
                    label="Observed severity (share of area, 2015–2026)"
                    low={place.observed_low}
                    medium={place.observed_medium}
                    high={place.observed_high}
                  />
                  <ShareBar
                    label="Model prediction (share of area)"
                    low={place.predicted_low}
                    medium={place.predicted_medium}
                    high={place.predicted_high}
                  />
                </div>

                <h4 className="mt-6 text-sm font-semibold uppercase tracking-wide text-navy">
                  Largest observed floods
                </h4>
                {place.flood_dates.length ? (
                  <ul className="mt-2 grid gap-1 text-xs text-ink sm:grid-cols-2">
                    {place.flood_dates.map((d) => (
                      <li key={d.date} className="flex justify-between rounded bg-panel px-3 py-1.5">
                        <span>{d.date}</span>
                        <span className="font-semibold text-navy">{d.flooded_km2} km² flooded</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs text-muted">No flooding was seen here by Sentinel-1 in 2015–2026.</p>
                )}
                {place.flood_dates_total > place.flood_dates.length && (
                  <p className="mt-1 text-[11px] text-muted">
                    {place.flood_dates_total} satellite dates with flooding in total.
                  </p>
                )}

                <h4 className="mt-6 text-sm font-semibold uppercase tracking-wide text-navy">
                  Real factors (median over the division)
                </h4>
                <dl className="mt-2 grid gap-2 text-xs sm:grid-cols-2">
                  {FACTORS.map(([key, label, unit]) => (
                    <div key={key} className="flex justify-between border-b border-panel py-1">
                      <dt className="text-muted">{label}</dt>
                      <dd className="font-semibold text-navy">
                        {num(place[key])} {unit}
                      </dd>
                    </div>
                  ))}
                  <div className="flex justify-between border-b border-panel py-1">
                    <dt className="text-muted">Main land cover</dt>
                    <dd className="font-semibold text-navy">{place.landcover}</dd>
                  </div>
                </dl>
                <p className="mt-4 text-[11px] leading-4 text-muted">{place.source}</p>
              </div>
            )}

            <Link
              to="/methodology"
              className="mt-6 inline-block text-xs font-semibold text-navy underline hover:text-teal"
            >
              How the data and model were built →
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}
