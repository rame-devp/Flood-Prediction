import { useEffect, useState } from "react";
import { Link, Route, Routes, useLocation } from "react-router-dom";
import api from "./api.js";
import NoticeBar from "./components/NoticeBar.jsx";
import Navbar from "./components/Navbar.jsx";
import Home from "./pages/Home.jsx";
import Methodology from "./pages/Methodology.jsx";

export default function App() {
  const [config, setConfig] = useState(null);
  const [configError, setConfigError] = useState(null);
  const routerLocation = useLocation();

  useEffect(() => {
    api.config().then(setConfig).catch((error) => setConfigError(error.message));
  }, []);

  // Go to the linked section, or to the top of a new page.
  useEffect(() => {
    const target = document.getElementById(routerLocation.hash.slice(1));
    if (target) target.scrollIntoView();
    else window.scrollTo(0, 0);
  }, [routerLocation]);

  return (
    <div className="min-h-screen">
      <NoticeBar text={config?.notice} />
      <Navbar />
      {configError ? (
        <div
          role="alert"
          className="mx-auto mt-10 max-w-3xl rounded-2xl border border-danger/40 bg-danger-soft p-6 text-danger"
        >
          <h2 className="font-semibold">Cannot reach the FloodGuard server</h2>
          <p className="mt-2 text-sm">{configError}</p>
          <p className="mt-3 text-sm">Double-click start.bat in the project folder, then reload this page.</p>
        </div>
      ) : (
        <Routes>
          <Route path="/" element={<Home config={config} />} />
          <Route path="/methodology" element={<Methodology config={config} />} />
          <Route
            path="*"
            element={
              <div className="mx-auto mt-20 max-w-2xl px-6 text-center">
                <h1 className="text-3xl font-bold text-navy">Page not found</h1>
                <Link to="/" className="pill-button mt-6 inline-block px-6 py-3">
                  Back to the forecast
                </Link>
              </div>
            }
          />
        </Routes>
      )}
    </div>
  );
}
