import { useCallback, useEffect, useState } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import api from "./api.js";
import NoticeBar from "./components/NoticeBar.jsx";
import Navbar from "./components/Navbar.jsx";
import Home from "./pages/Home.jsx";
import Methodology from "./pages/Methodology.jsx";

/**
 * App owns the Location selector; the scenario is auto-generated from
 * Open-Meteo rainfall whenever the location changes.
 * Every section below the hero reads from the same dashboard response.
 */
export default function App() {
  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState(null);
  const [location, setLocation] = useState("Batticaloa Town");
  const [scenario, setScenario] = useState("Normal");
  const [dashboard, setDashboard] = useState(null);
  const [dashboardError, setDashboardError] = useState(null);
  const [loading, setLoading] = useState(true);
  const routerLocation = useLocation();

  // Load config once: gives us the location/scenario lists and bounds.
  useEffect(() => {
    let cancelled = false;
    api
      .config()
      .then((data) => {
        if (cancelled) return;
        setConfig(data);
        setLocation(data.default_location);
        // scenario is driven by the Open-Meteo current-conditions panel
        // (see CurrentConditions) so we do not override it here.
      })
      .catch((error) => {
        if (!cancelled) setConfigError(error.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Reload the dashboard whenever either selector changes.
  useEffect(() => {
    if (!config) return;
    let cancelled = false;
    setLoading(true);
    api
      .dashboard(location, scenario)
      .then((data) => {
        if (cancelled) return;
        setDashboard(data);
        setDashboardError(null);
      })
      .catch((error) => {
        if (!cancelled) setDashboardError(error.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [config, location, scenario]);

  // Reset scroll position when the page changes.
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [routerLocation.pathname]);

  const shared = {
    config,
    location,
    setLocation,
    scenario,
    setScenario,
    dashboard,
    dashboardError,
    loading,
  };

  return (
    <div className="min-h-screen bg-white">
      <NoticeBar text={config?.notice} />
      <Navbar />
      {configError ? (
        <div
          role="alert"
          className="mx-auto mt-10 max-w-3xl rounded-2xl border border-red-300 bg-red-50 p-6 text-red-800"
        >
          <h2 className="font-semibold">Cannot reach the FloodGuard API</h2>
          <p className="mt-2 text-sm">{configError}</p>
          <p className="mt-3 text-sm">
            Start the backend with{" "}
            <code className="rounded bg-red-100 px-2 py-1">
              .venv\Scripts\python.exe -m uvicorn backend.app:app --port 8000
            </code>
          </p>
        </div>
      ) : (
        <Routes>
          <Route path="/" element={<Home {...shared} />} />
          <Route path="/methodology" element={<Methodology {...shared} />} />
          <Route
            path="*"
            element={
              <div className="mx-auto mt-20 max-w-2xl px-6 text-center">
                <h1 className="text-3xl font-bold text-navy">Page not found</h1>
                <a href="/" className="pill-button mt-6 inline-block px-6 py-3">
                  Back Home
                </a>
              </div>
            }
          />
        </Routes>
      )}
    </div>
  );
}
