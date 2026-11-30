import { useEffect, useState } from "react";
import axios from "axios";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8001";

const FEATURES = [
  { key: "elevation_m", label: "Elevation", unit: "m", min: 0, max: 100, step: 1 },
  { key: "rainfall_mm", label: "7-day Rainfall", unit: "mm", min: 0, max: 350, step: 1 },
  { key: "distance_to_river_m", label: "Distance to River", unit: "m", min: 0, max: 5000, step: 10 },
  { key: "ndvi", label: "NDVI", unit: "", min: -1, max: 1, step: 0.01 },
];

const INITIAL_FEATURES = {
  elevation_m: 5,
  rainfall_mm: 120,
  distance_to_river_m: 300,
  ndvi: 0.35,
};

const SEVERITY_ORDER = ["Low", "Medium", "High"];

const SEVERITY_UI = {
  Low: { emoji: "🟢", bar: "bg-green-500", text: "text-green-700", card: "bg-green-50 border-green-300" },
  Medium: { emoji: "🟡", bar: "bg-yellow-400", text: "text-yellow-700", card: "bg-yellow-50 border-yellow-300" },
  High: { emoji: "🔴", bar: "bg-red-500", text: "text-red-700", card: "bg-red-50 border-red-300" },
};

const LEVEL_EMOJI = { Low: "🟢", Medium: "🟡", High: "🟠", Critical: "🔴" };

const LEVEL_CELL = {
  Low: { bg: "#dcfce7", fg: "#166534" },
  Medium: { bg: "#fef9c3", fg: "#854d0e" },
  High: { bg: "#ffedd5", fg: "#9a3412" },
  Critical: { bg: "#fee2e2", fg: "#991b1b" },
};

const ALERT_STYLES = {
  green: { bg: "#16a34a", fg: "#ffffff", emoji: "🟢" },
  yellow: { bg: "#facc15", fg: "#1f2937", emoji: "🟡" },
  orange: { bg: "#f97316", fg: "#ffffff", emoji: "🟠" },
  red: { bg: "#dc2626", fg: "#ffffff", emoji: "🔴" },
};

async function getJson(path) {
  const response = await fetch(`${API_URL}${path}`);
  if (!response.ok) {
    throw new Error(`Request failed (${response.status})`);
  }
  return response.json();
}

async function postJson(path, body) {
  const response = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err.detail) {
        detail = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
      }
    } catch {
      /* keep default message */
    }
    throw new Error(detail);
  }
  return response.json();
}

function FeatureInput({ feature, value, onChange }) {
  const sliderValue = value === "" ? feature.min : value;
  return (
    <div className="mb-5">
      <div className="flex items-center justify-between mb-1">
        <label className="text-sm font-semibold text-slate-700">{feature.label}</label>
        <span className="text-xs text-slate-500">{feature.unit}</span>
      </div>
      <input
        type="range"
        min={feature.min}
        max={feature.max}
        step={feature.step}
        value={sliderValue}
        onChange={(e) => onChange(feature.key, Number(e.target.value))}
        className="w-full accent-blue-600"
      />
      <input
        type="number"
        min={feature.min}
        max={feature.max}
        step={feature.step}
        value={value}
        onChange={(e) =>
          onChange(feature.key, e.target.value === "" ? "" : Number(e.target.value))
        }
        className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
      />
    </div>
  );
}

function ErrorBox({ message }) {
  if (!message) return null;
  return (
    <div className="mt-4 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-700">
      ⚠️ {message}
    </div>
  );
}

export default function App() {
  const [features, setFeatures] = useState(INITIAL_FEATURES);
  const [activeTab, setActiveTab] = useState("predict");

  // Data loaded from the backend (your project data)
  const [health, setHealth] = useState(null);
  const [locations, setLocations] = useState({});
  const [scenarios, setScenarios] = useState({});
  const [matrix, setMatrix] = useState([]);
  const [backendError, setBackendError] = useState("");

  // Tab 1
  const [prediction, setPrediction] = useState(null);
  const [predictLoading, setPredictLoading] = useState(false);
  const [predictError, setPredictError] = useState("");

  // Tab 2
  const [locationChoice, setLocationChoice] = useState("Batticaloa Town");
  const [riskResult, setRiskResult] = useState(null);
  const [riskLoading, setRiskLoading] = useState(false);
  const [riskError, setRiskError] = useState("");

  useEffect(() => {
    Promise.all([
      getJson("/health"),
      getJson("/locations"),
      getJson("/scenarios"),
      getJson("/risk-matrix"),
    ])
      .then(([healthData, locationData, scenarioData, matrixData]) => {
        setHealth(healthData);
        setLocations(locationData);
        setScenarios(scenarioData);
        setMatrix(matrixData);
        setBackendError("");
      })
      .catch(() => {
        setBackendError(
          `Cannot reach the backend at ${API_URL}. Start it with: python -m uvicorn main:app --reload --port 8001`
        );
      });
  }, []);

  const selectedLocation = locations[locationChoice];

  useEffect(() => {
    if (!selectedLocation) {
      setRiskResult(null);
      setRiskError("");
      return undefined;
    }

    const controller = new AbortController();
    setRiskLoading(true);
    setRiskResult(null);
    setRiskError("");

    axios
      .post(
        `${API_URL}/risk-index`,
        { location: locationChoice, scenario: "Heavy" },
        { signal: controller.signal },
      )
      .then(({ data }) => {
        setRiskResult(data);
      })
      .catch((error) => {
        if (axios.isCancel(error)) return;
        const detail = error.response?.data?.detail;
        setRiskError(
          typeof detail === "string"
            ? detail
            : `Could not fetch risk data from ${API_URL}.`,
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setRiskLoading(false);
        }
      });

    return () => controller.abort();
  }, [locationChoice, selectedLocation]);

  const updateFeature = (key, value) => {
    setFeatures((prev) => ({ ...prev, [key]: value }));
  };

  const buildFeaturePayload = () => {
    const payload = {};
    for (const feature of FEATURES) {
      const value = features[feature.key];
      if (value === "" || Number.isNaN(value)) {
        throw new Error(`Please enter a value for ${feature.label}.`);
      }
      payload[feature.key] = Number(value);
    }
    return payload;
  };

  const handlePredict = async () => {
    setPredictLoading(true);
    setPredictError("");
    try {
      const data = await postJson("/predict", buildFeaturePayload());
      setPrediction(data);
    } catch (err) {
      setPrediction(null);
      setPredictError(err.message);
    } finally {
      setPredictLoading(false);
    }
  };

  const tabClass = (name) =>
    `px-5 py-2 text-sm font-semibold rounded-t-lg border-b-2 transition ${
      activeTab === name
        ? "border-blue-600 text-blue-700 bg-white"
        : "border-transparent text-slate-500 hover:text-slate-700"
    }`;

  const severityUi = prediction ? SEVERITY_UI[prediction.severity] : null;
  const alertStyle = riskResult ? ALERT_STYLES[riskResult.alert_color] : null;
  const riskPercent = riskResult
    ? Math.min(100, Math.max(0, riskResult.risk_index * 100))
    : 0;

  const matrixLookup = {};
  for (const row of matrix) {
    matrixLookup[`${row.Location}|${row.Scenario}`] = row;
  }
  const locationNames = Object.keys(locations);
  const scenarioNames = Object.keys(scenarios);

  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-slate-900 text-white px-6 py-4 shadow">
        <h1 className="text-xl md:text-2xl font-bold">
          🚨 Flood Risk Prediction System - Eastern SL
        </h1>
        <p className="text-xs md:text-sm text-slate-300 mt-1">
          Team InnovateNexus · Batticaloa · Ampara · Trincomalee
        </p>
      </header>

      {backendError && (
        <div className="bg-red-100 border-b border-red-300 px-6 py-3 text-sm text-red-800">
          ⚠️ {backendError}
        </div>
      )}

      <div className="flex flex-1 flex-col md:flex-row">
        {/* Sidebar */}
        <aside className="w-full md:w-80 bg-white border-r border-slate-200 p-5 md:overflow-y-auto">
          <h2 className="text-lg font-bold text-slate-800 mb-4">Input Features</h2>
          {FEATURES.map((feature) => (
            <FeatureInput
              key={feature.key}
              feature={feature}
              value={features[feature.key]}
              onChange={updateFeature}
            />
          ))}
          <button
            type="button"
            onClick={() => setFeatures(INITIAL_FEATURES)}
            className="w-full rounded-md border border-slate-300 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100"
          >
            Reset Values
          </button>
        </aside>

        {/* Main Area */}
        <main className="flex-1 p-5 md:p-8">
          <div className="flex flex-wrap gap-2 border-b border-slate-300">
            <button className={tabClass("predict")} onClick={() => setActiveTab("predict")}>
              Predict Severity
            </button>
            <button className={tabClass("risk")} onClick={() => setActiveTab("risk")}>
              Flood Risk Assessment 🌊
            </button>
            <button className={tabClass("matrix")} onClick={() => setActiveTab("matrix")}>
              Risk Matrix &amp; Charts
            </button>
          </div>

          <div className="bg-white rounded-b-lg rounded-tr-lg shadow p-6">
            {/* ---------------- TAB 1: PREDICT ---------------- */}
            {activeTab === "predict" && (
              <div>
                <h2 className="text-lg font-bold text-slate-800 mb-4">
                  Flood Severity Prediction (LightGBM)
                </h2>

                {health && !health.model_loaded && (
                  <div className="mb-4 rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-800">
                    ⚠️ The model file <b>lgbm_model.pkl</b> was not found. Copy it into the
                    <b> backend</b> folder and restart the backend. The other two tabs work without it.
                  </div>
                )}

                <button
                  onClick={handlePredict}
                  disabled={predictLoading}
                  className="rounded-md bg-blue-600 px-6 py-2 font-semibold text-white hover:bg-blue-700 disabled:opacity-60"
                >
                  {predictLoading ? "Predicting..." : "Predict Severity"}
                </button>

                <ErrorBox message={predictError} />

                {prediction && severityUi && (
                  <div className="mt-6">
                    <div className={`rounded-lg border p-6 text-center ${severityUi.card}`}>
                      <div className="text-5xl mb-2">{severityUi.emoji}</div>
                      <div className={`text-3xl font-extrabold ${severityUi.text}`}>
                        {prediction.severity} Severity
                      </div>
                    </div>

                    <h3 className="mt-6 mb-3 text-sm font-bold uppercase tracking-wide text-slate-600">
                      Class Probabilities
                    </h3>
                    {SEVERITY_ORDER.map((label, index) => {
                      const probability = prediction.probabilities[index] ?? 0;
                      const percent = (probability * 100).toFixed(1);
                      return (
                        <div key={label} className="mb-3">
                          <div className="flex justify-between text-sm mb-1">
                            <span className="font-medium text-slate-700">
                              {SEVERITY_UI[label].emoji} {label}
                            </span>
                            <span className="font-semibold text-slate-700">{percent}%</span>
                          </div>
                          <div className="h-4 w-full rounded-full bg-slate-200 overflow-hidden">
                            <div
                              className={`h-4 rounded-full transition-all duration-500 ${SEVERITY_UI[label].bar}`}
                              style={{ width: `${percent}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* ---------------- TAB 2: FLOOD RISK ASSESSMENT ---------------- */}
            {activeTab === "risk" && (
              <div>
                <h2 className="text-lg font-bold text-slate-800 mb-4">
                  Flood Risk Assessment 🌊
                </h2>

                <div className="grid gap-5 md:grid-cols-2">
                  {/* Location */}
                  <div>
                    <label className="block text-sm font-semibold text-slate-700 mb-1">
                      Location
                    </label>
                    <select
                      value={locationChoice}
                      onChange={(e) => setLocationChoice(e.target.value)}
                      className="w-full rounded-md border border-slate-300 px-2 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                    >
                      {locationNames.map((name) => (
                        <option key={name} value={name}>
                          {name}
                        </option>
                      ))}
                    </select>

                    {selectedLocation && (
                      <p className="mt-2 text-xs text-slate-500">
                        Elevation {selectedLocation.elevation} m · River distance{" "}
                        {selectedLocation.distance_to_river} m · Past floods{" "}
                        {selectedLocation.historical_floods}
                      </p>
                    )}
                  </div>
                </div>

                {riskLoading && (
                  <p className="mt-6 text-center font-medium text-blue-700" role="status">
                    Fetching real-time risk data...
                  </p>
                )}
                <ErrorBox message={riskError} />

                {riskResult && alertStyle && (
                  <div className="mt-6">
                    <div className="text-center">
                      <div className="text-sm font-bold uppercase tracking-wide text-slate-500">
                        {riskResult.location} · Heavy scenario
                      </div>
                      <div className="text-7xl font-extrabold text-slate-900">
                        {riskResult.risk_index.toFixed(3)}
                      </div>
                    </div>

                    <div className="mt-4 h-6 w-full rounded-full bg-slate-200 overflow-hidden">
                      <div
                        className="h-6 rounded-full transition-all duration-500"
                        style={{ width: `${riskPercent}%`, backgroundColor: alertStyle.bg }}
                      />
                    </div>
                    <div className="mt-1 flex justify-between text-xs text-slate-400">
                      <span>0.00</span>
                      <span>0.25</span>
                      <span>0.50</span>
                      <span>0.75</span>
                      <span>1.00</span>
                    </div>

                    <div
                      className="mt-6 rounded-lg p-5 text-center shadow"
                      style={{ backgroundColor: alertStyle.bg, color: alertStyle.fg }}
                    >
                      <div className="text-3xl font-extrabold">
                        {alertStyle.emoji} {riskResult.alert_level}
                      </div>
                      <div className="mt-2 text-sm font-medium">
                        Risk class: {riskResult.severity} | Alert color:{" "}
                        {riskResult.alert_color.toUpperCase()}
                      </div>
                    </div>

                    <h3 className="mt-6 mb-3 text-sm font-bold uppercase tracking-wide text-slate-600">
                      What adds to the risk
                    </h3>
                    {riskResult.breakdown.map((item) => (
                      <div key={item.factor} className="mb-3">
                        <div className="flex justify-between text-sm mb-1">
                          <span className="font-medium text-slate-700">{item.factor}</span>
                          <span className="text-slate-600">
                            {item.contribution.toFixed(4)} of {item.max.toFixed(2)}
                          </span>
                        </div>
                        <div className="h-3 w-full rounded-full bg-slate-200 overflow-hidden">
                          <div
                            className="h-3 rounded-full bg-blue-500 transition-all duration-500"
                            style={{ width: `${Math.min(100, (item.contribution / item.max) * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* ---------------- TAB 3: MATRIX & CHARTS ---------------- */}
            {activeTab === "matrix" && (
              <div>
                <h2 className="text-lg font-bold text-slate-800 mb-4">
                  Risk Index: Locations × Scenarios
                </h2>

                {matrix.length === 0 ? (
                  <p className="text-sm text-slate-500">
                    No data yet. Make sure the backend is running.
                  </p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-sm">
                      <thead>
                        <tr>
                          <th className="border border-slate-200 bg-slate-100 px-3 py-2 text-left">
                            Location
                          </th>
                          {scenarioNames.map((scenarioName) => (
                            <th
                              key={scenarioName}
                              className="border border-slate-200 bg-slate-100 px-3 py-2 text-center"
                            >
                              {scenarioName}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {locationNames.map((locationName) => (
                          <tr key={locationName}>
                            <td className="border border-slate-200 px-3 py-2 font-semibold text-slate-700">
                              {locationName}
                            </td>
                            {scenarioNames.map((scenarioName) => {
                              const cell = matrixLookup[`${locationName}|${scenarioName}`];
                              if (!cell) {
                                return (
                                  <td
                                    key={scenarioName}
                                    className="border border-slate-200 px-3 py-2 text-center"
                                  >
                                    -
                                  </td>
                                );
                              }
                              const style = LEVEL_CELL[cell.Risk_Level];
                              return (
                                <td
                                  key={scenarioName}
                                  className="border border-slate-200 px-3 py-2 text-center font-semibold"
                                  style={{ backgroundColor: style.bg, color: style.fg }}
                                >
                                  {cell.Risk_Index.toFixed(4)} {LEVEL_EMOJI[cell.Risk_Level]}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                <p className="mt-3 text-xs text-slate-500">
                  🟢 Low (&lt;0.25) · 🟡 Medium (0.25-0.50) · 🟠 High (0.50-0.75) · 🔴 Critical
                  (&gt;0.75)
                </p>

                <h3 className="mt-8 mb-3 text-sm font-bold uppercase tracking-wide text-slate-600">
                  Heatmap
                </h3>
                <img
                  src={`${API_URL}/figures/risk_index_heatmap.png`}
                  alt="Risk index heatmap"
                  className="w-full max-w-3xl rounded-md border border-slate-200"
                />

                <h3 className="mt-8 mb-3 text-sm font-bold uppercase tracking-wide text-slate-600">
                  Bar Chart
                </h3>
                <img
                  src={`${API_URL}/figures/risk_index_bar_chart.png`}
                  alt="Risk index bar chart"
                  className="w-full max-w-4xl rounded-md border border-slate-200"
                />
              </div>
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
