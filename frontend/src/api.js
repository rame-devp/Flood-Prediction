/**
 * API client for the FloodGuard backend.
 *
 * Every response includes the research-prototype notice from the server;
 * this module never invents values of its own.
 */

const BASE = "";

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
  } catch (error) {
    throw new Error(
      `Cannot reach the FloodGuard API (${error.message}). ` +
        "Is the backend running on port 8000?"
    );
  }

  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }

  if (!response.ok) {
    // FastAPI validation errors carry a list of field messages.
    const detail = body && body.detail;
    const message = Array.isArray(detail)
      ? detail
          .map((item) => `${(item.loc || []).join(".")}: ${item.msg}`)
          .join("; ")
      : detail || `Request failed with status ${response.status}`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return body;
}

export const api = {
  config: () => request("/api/config"),
  dashboard: (location, scenario) =>
    request(
      `/api/dashboard?location=${encodeURIComponent(location)}` +
        `&scenario=${encodeURIComponent(scenario)}`
    ),
  metrics: () => request("/api/metrics"),
  featureImportance: () => request("/api/feature-importance"),
  districtSummary: () => request("/api/district-summary"),
  places: () => request("/api/places"),
  place: (gnId) => request(`/api/places/${encodeURIComponent(gnId)}`),
  hazardMap: () => request("/api/hazard-map"),
  methodology: () => request("/api/methodology"),
  shelters: (location) =>
    request(
      `/api/shelters${location ? `?location=${encodeURIComponent(location)}` : ""}`
    ),
  riskMatrix: () => request("/api/risk-matrix"),
  currentConditions: (location) =>
    request(`/api/current-conditions/${encodeURIComponent(location)}`),
  floodStory: () => request("/api/flood-story"),
  researchSummary: () => request("/api/research-summary"),
  chirpsForecast: (location) =>
    request(`/api/chirps-forecast/${encodeURIComponent(location)}`),
};

export default api;
