import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import api from "../api.js";

const CLASS_COLORS = {
  Low: "#7fd1b0",
  Medium: "#e8c66a",
  High: "#f0975a",
  Critical: "#ef6b73",
};

// District search terms (six towns + three districts, per the brief).
const DISTRICT_CENTROIDS = {
  Batticaloa: { lat: 7.7102, lng: 81.6924, zoom: 10 },
  Ampara: { lat: 7.2975, lng: 81.682, zoom: 10 },
  Trincomalee: { lat: 8.5874, lng: 81.2152, zoom: 10 },
};

// GN-division shading: share of area (observed) or model probability (predicted).
const SHADE_STEPS = [
  [0.5, "#ef6b73"],
  [0.25, "#f0975a"],
  [0.1, "#e8c66a"],
  [0.02, "#8fb4d9"],
  [0, "#2a3b4d"],
];
const MAP_MODES = {
  observed: { key: "flooded_share", label: "Seen flooded by satellite (share of area, 2015–2026)" },
  predicted: { key: "p_flood", label: "Model flood probability (trained on the real record)" },
};
const shade = (v) => (v === null || v === undefined ? null : SHADE_STEPS.find(([min]) => v >= min)[1]);
const escapeHtml = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const asPct = (v) => (v === null || v === undefined ? "no data" : `${(v * 100).toFixed(1)}%`);

function townIcon(color) {
  return L.divIcon({
    className: "",
    html:
      `<span style="display:block;width:16px;height:16px;border-radius:50%;` +
      `background:${color};border:3px solid #fff;` +
      `box-shadow:0 1px 4px rgba(7,60,91,.5)"></span>`,
    iconSize: [16, 16],
    iconAnchor: [8, 8],
  });
}

// Approximate Eastern Sri Lanka coastline (lat, lng), north to south.
const COAST = [
  [9.05, 80.95], [8.85, 81.08], [8.6, 81.23], [8.52, 81.2], [8.45, 81.3],
  [8.25, 81.38], [8.0, 81.48], [7.85, 81.55], [7.7, 81.72], [7.5, 81.82],
  [7.3, 81.86], [7.05, 81.88], [6.85, 81.83], [6.65, 81.75],
];
const BOUNDS = { north: 9.1, south: 6.6, west: 80.7, east: 82.1 };

/** Offline fallback: coastline and towns projected from real coordinates. */
function OfflineMap({ towns }) {
  const w = 300;
  const h = 360;
  const px = (lng) => ((lng - BOUNDS.west) / (BOUNDS.east - BOUNDS.west)) * w;
  const py = (lat) => ((BOUNDS.north - lat) / (BOUNDS.north - BOUNDS.south)) * h;
  const coast = COAST.map(([lat, lng], i) => `${i ? "L" : "M"}${px(lng).toFixed(1)},${py(lat).toFixed(1)}`).join(" ");
  const sea = `${coast} L${w},${py(COAST[COAST.length - 1][0])} L${w},0 L${px(COAST[0][1])},0 Z`;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-[260px] w-auto sm:h-[380px]" role="img"
      aria-label="Simplified map of the six monitored towns on the coast of Eastern Sri Lanka">
      <path d={sea} fill="#0d1a26" />
      <path d={coast} fill="none" stroke="#5f7a8f" strokeWidth="1.5" />
      <text x={w - 12} y={h / 2} textAnchor="end" fontSize="11" fill="#5f7a8f" fontStyle="italic">Bay of Bengal</text>
      {towns.map((town) => (
        <g key={town.name}>
          <circle cx={px(town.longitude)} cy={py(town.latitude)} r="6" fill={CLASS_COLORS[town.class]} stroke="#0a0b10" strokeWidth="2" />
          <text x={px(town.longitude) - 10} y={py(town.latitude) + 4} textAnchor="end" fontSize="11" fill="#d9d6e3">
            {town.name}
          </text>
        </g>
      ))}
    </svg>
  );
}

/**
 * Hazard Map: Leaflet + OpenStreetMap tiles (darkened in CSS) with the six demo towns coloured
 * by risk class and illustrative circle overlays sized by index.
 * Falls back to a projected coastline sketch if no tiles can load.
 */
export default function HazardMap({ dashboard, location, setLocation }) {
  const mapRef = useRef(null);
  const mapInstance = useRef(null);
  const layersRef = useRef(null);
  const [tilesOk, setTilesOk] = useState(true);
  const [query, setQuery] = useState("");
  const [gnData, setGnData] = useState(null);
  const [gnError, setGnError] = useState(null);
  const [mode, setMode] = useState("observed");

  const towns = dashboard?.towns || [];

  // Build the map once.
  useEffect(() => {
    if (!mapRef.current || mapInstance.current) return;

    const map = L.map(mapRef.current, {
      center: [7.7102, 81.6924],
      zoom: 8,
      scrollWheelZoom: false,
      attributionControl: true,
    });
    mapInstance.current = map;

    const tiles = L.tileLayer(
      "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      {
        maxZoom: 18,
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        className: "storm-tiles",
      }
    );
    // One failed tile is normal; only fall back when nothing has loaded.
    let loaded = 0;
    let failed = 0;
    tiles.on("tileload", () => {
      loaded += 1;
      setTilesOk(true);
    });
    tiles.on("tileerror", () => {
      failed += 1;
      if (loaded === 0 && failed >= 4) setTilesOk(false);
    });
    tiles.addTo(map);

    layersRef.current = {
      gn: L.layerGroup().addTo(map),
      circles: L.layerGroup().addTo(map),
      markers: L.layerGroup().addTo(map),
    };

    // Invalidate size after layout settles (rounded card animation).
    setTimeout(() => map.invalidateSize(), 250);

    return () => {
      map.remove();
      mapInstance.current = null;
    };
  }, []);

  // Real GN divisions (Copernicus GFM flood record + model), loaded once.
  useEffect(() => {
    let cancelled = false;
    api
      .hazardMap()
      .then((data) => !cancelled && setGnData(data))
      .catch((err) => !cancelled && setGnError(err.message));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const layers = layersRef.current;
    if (!layers || !gnData) return;
    layers.gn.clearLayers();
    const key = MAP_MODES[mode].key;
    L.geoJSON(gnData, {
      style: (feature) => {
        const color = shade(feature.properties[key]);
        return color
          ? { color: "#0a0b10", weight: 0.4, fillColor: color, fillOpacity: 0.55 }
          : { color: "#0a0b10", weight: 0.4, fillOpacity: 0 };
      },
      onEachFeature: (feature, layer) => {
        const p = feature.properties;
        layer.bindPopup(
          `<strong>${escapeHtml(p.name)}</strong><br/>${escapeHtml(p.ds_division)} DS · ${escapeHtml(p.district)}` +
            `<br/>Seen flooded: ${asPct(p.flooded_share)} of area` +
            `<br/>Average days flooded: ${p.mean_flood_days ?? "no data"}` +
            `<br/>Model flood probability: ${asPct(p.p_flood)}`
        );
      },
    }).addTo(layers.gn);
  }, [gnData, mode]);

  // Redraw markers whenever the scenario changes.
  useEffect(() => {
    const layers = layersRef.current;
    if (!layers || !towns.length) return;

    layers.markers.clearLayers();
    layers.circles.clearLayers();

    towns.forEach((town) => {
      const color = CLASS_COLORS[town.class] || "#7fd1b0";

      // Illustrative overlay (NOT a measured flood extent).
      L.circle([town.latitude, town.longitude], {
        radius: town.overlay_radius_m,
        color,
        fillColor: color,
        fillOpacity: 0.18,
        opacity: 0.55,
        weight: 1.5,
      }).addTo(layers.circles);

      const marker = L.marker([town.latitude, town.longitude], {
        icon: townIcon(color),
        title: `${town.name} - ${town.class} (${town.index.toFixed(2)})`,
      }).addTo(layers.markers);

      marker.bindPopup(
        `<strong>${town.name}</strong><br/>District: ${town.district}<br/>` +
          `Risk class: ${town.class}<br/>Index: ${town.index.toFixed(2)}` +
          `<br/><em>Scenario demo value</em>`
      );
      marker.on("click", () => setLocation(town.name));
    });
  }, [towns, setLocation]);

  // Search: filter the six towns and three districts, fly to the match.
  function runSearch(event) {
    event.preventDefault();
    const term = query.trim().toLowerCase();
    if (!term) return;

    const town = towns.find((item) => item.name.toLowerCase().includes(term));
    if (town && mapInstance.current) {
      mapInstance.current.flyTo([town.latitude, town.longitude], 13, {
        duration: 0.8,
      });
      setLocation(town.name);
      return;
    }

    const district = Object.keys(DISTRICT_CENTROIDS).find((name) =>
      name.toLowerCase().includes(term)
    );
    if (district && mapInstance.current) {
      const centre = DISTRICT_CENTROIDS[district];
      mapInstance.current.flyTo([centre.lat, centre.lng], centre.zoom, {
        duration: 0.8,
      });
      return;
    }

    const gn = gnData?.features.find((f) => (f.properties.name || "").toLowerCase().includes(term));
    if (gn && mapInstance.current) {
      mapInstance.current.flyToBounds(L.geoJSON(gn).getBounds(), { duration: 0.8, maxZoom: 14 });
    }
  }

  const searchHint = useMemo(() => {
    const term = query.trim().toLowerCase();
    if (!term) return null;
    const townMatch = towns.some((item) =>
      item.name.toLowerCase().includes(term)
    );
    const districtMatch = Object.keys(DISTRICT_CENTROIDS).some((name) =>
      name.toLowerCase().includes(term)
    );
    const gnMatch = gnData?.features.some((f) => (f.properties.name || "").toLowerCase().includes(term));
    if (!townMatch && !districtMatch && !gnMatch) {
      return `No town, district or GN division matches "${query}".`;
    }
    return null;
  }, [query, towns, gnData]);

  return (
    <section id="hazard-map" className="mx-auto max-w-[1200px] px-4 sm:px-6">
      <div className="card rounded-[28px] p-4 sm:p-6">
        <div className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-2xl bg-panel text-navy">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <polygon points="1 6 6 1 11 6 11 12 6 17 1 12" />
                <path d="M13 6l5-5 5 5" />
                <path d="M13 17l5 5 5-5" />
                <path d="M18 6v11" />
              </svg>
            </div>
            <div>
              <h2 className="text-2xl font-bold text-navy">Hazard Map</h2>
              <p className="text-sm text-muted">
                GN divisions from the real satellite flood record, plus the six towns' scenario risk.
              </p>
            </div>
          </div>

          {/* Search box: Refined with glass-like look */}
          <form onSubmit={runSearch} role="search" className="w-full sm:w-80">
            <label htmlFor="map-search" className="sr-only">
              Search by town, district or GN division
            </label>
            <div className="relative group">
              <span
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted transition-colors group-focus-within:text-teal"
                aria-hidden="true"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="11" cy="11" r="7" />
                  <path d="M20 20l-3.5-3.5" strokeLinecap="round" />
                </svg>
              </span>
              <input
                id="map-search"
                type="search"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search town, district or GN division..."
                className="w-full rounded-full border border-map-border bg-panel/50 py-2.5 pl-9 pr-4 text-sm text-ink placeholder:text-muted transition-all focus:border-teal focus:bg-white/10 focus:ring-4 focus:ring-teal/10 outline-none"
              />
            </div>
            {searchHint && (
              <p role="status" className="mt-2 text-xs text-alert-urgent-ink animate-pulse">
                {searchHint}
              </p>
            )}
          </form>
        </div>

        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Map shading">
          {Object.keys(MAP_MODES).map((value) => (
            <button
              key={value}
              type="button"
              onClick={() => setMode(value)}
              aria-pressed={mode === value}
              className={`rounded-full border px-3 py-1.5 text-xs font-semibold transition ${
                mode === value ? "border-teal bg-teal/30 text-navy" : "border-map-border text-muted hover:text-navy"
              }`}
            >
              {value === "observed" ? "Observed floods" : "Model prediction"}
            </button>
          ))}
        </div>
        {gnError && (
          <p role="alert" className="mb-3 text-xs text-alert-urgent-ink">
            GN divisions could not load: {gnError}
          </p>
        )}

        {/* Map frame: Higher radius and stronger shadow to match design */}
        <div className="relative overflow-hidden rounded-[24px] border border-map-border bg-map-land shadow-inner">
          {/* The Leaflet map stays mounted; the offline view sits on top. */}
          <div ref={mapRef} className="h-[380px] w-full sm:h-[520px]" />
          {!tilesOk && (
            <div className="absolute inset-0 z-[900] flex flex-col items-center justify-center gap-3 bg-map-land p-6 text-center">
              <p className="text-sm font-semibold text-navy">Offline map</p>
              <p className="text-xs text-muted">
                Map tiles cannot load, so this simplified coastline is shown. Town positions are real.
              </p>
              <OfflineMap towns={towns} />
            </div>
          )}

          {/* Legend: Polished with glass effect */}
          <div className="absolute bottom-4 right-4 z-[1000] rounded-2xl border border-white/10 bg-[#0d0f15]/85 p-4 text-xs shadow-lg backdrop-blur-md">
            <p className="mb-2 font-bold text-navy">Legend</p>
            <p className="mb-2 max-w-[200px] text-[11px] leading-4 text-muted">{MAP_MODES[mode].label}</p>
            <ul className="mb-3 space-y-1">
              {SHADE_STEPS.map(([min, color], i) => (
                <li key={min} className="flex items-center gap-2">
                  <span className="inline-block h-3 w-3 rounded-sm" style={{ background: color }} />
                  <span className="text-muted">
                    {i === 0 ? `${min * 100}% or more` : `${min * 100}–${SHADE_STEPS[i - 1][0] * 100}%`}
                  </span>
                </li>
              ))}
            </ul>
            <ul className="space-y-2">
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-full bg-teal opacity-60" />
                <span className="text-muted">Risk overlay (illustrative)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-full border-2 border-white bg-risk-high shadow-sm" />
                <span className="text-muted">Town marker</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-sm border border-white/60 bg-white/20" />
                <span className="text-muted">Shelter (placeholder)</span>
              </li>
            </ul>
          </div>
        </div>

        <p className="mt-4 text-center text-xs font-medium text-navy">
          Shaded divisions: real Copernicus GFM (Sentinel-1) flood observations 2015–2026, or the model trained on them.
        </p>
        <p className="mt-1 text-center text-[11px] text-muted">
          Town circles are illustrative scenario overlays from the team risk index, not measured flood extents.
          Satellites pass every 6–12 days, so short floods can be missed.
        </p>
      </div>
    </section>
  );
}