import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const CLASS_COLORS = {
  Low: "#75DDDF",
  Medium: "#8FC7E8",
  High: "#E8A33D",
  Critical: "#E5736A",
};

// District search terms (six towns + three districts, per the brief).
const DISTRICT_CENTROIDS = {
  Batticaloa: { lat: 7.7102, lng: 81.6924, zoom: 10 },
  Ampara: { lat: 7.2975, lng: 81.682, zoom: 10 },
  Trincomalee: { lat: 8.5874, lng: 81.2152, zoom: 10 },
};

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

/**
 * Hazard Map: Leaflet + OpenStreetMap with the six demo towns coloured
 * by risk class and illustrative circle overlays sized by index.
 * Falls back to a friendly message (plus an SVG town list) if tiles fail.
 */
export default function HazardMap({ dashboard, location, setLocation }) {
  const mapRef = useRef(null);
  const mapInstance = useRef(null);
  const layersRef = useRef(null);
  const [tilesOk, setTilesOk] = useState(true);
  const [query, setQuery] = useState("");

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
      }
    );
    tiles.on("tileerror", () => setTilesOk(false));
    tiles.on("tileload", () => setTilesOk(true));
    tiles.addTo(map);

    layersRef.current = { markers: L.layerGroup().addTo(map), circles: L.layerGroup().addTo(map) };

    // Invalidate size after layout settles (rounded card animation).
    setTimeout(() => map.invalidateSize(), 250);

    return () => {
      map.remove();
      mapInstance.current = null;
    };
  }, []);

  // Redraw markers whenever the scenario changes.
  useEffect(() => {
    const layers = layersRef.current;
    if (!layers || !towns.length) return;

    layers.markers.clearLayers();
    layers.circles.clearLayers();

    towns.forEach((town) => {
      const color = CLASS_COLORS[town.class] || "#75DDDF";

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
    if (!townMatch && !districtMatch) {
      return `No town or district matches "${query}". Try one of the six demo towns.`;
    }
    return null;
  }, [query, towns]);

  return (
    <section id="hazard-map" className="mx-auto max-w-[1200px] px-4 sm:px-6">
      <div className="rounded-[32px] border border-map-border bg-white p-4 shadow-card sm:p-6">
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
                Six demo towns, coloured by scenario risk class.
              </p>
            </div>
          </div>

          {/* Search box: Refined with glass-like look */}
          <form onSubmit={runSearch} role="search" className="w-full sm:w-80">
            <label htmlFor="map-search" className="sr-only">
              Search by town or district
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
                placeholder="Search by town or district..."
                className="w-full rounded-full border border-map-border bg-panel/50 py-2.5 pl-9 pr-4 text-sm text-ink placeholder:text-muted transition-all focus:border-teal focus:bg-white focus:ring-4 focus:ring-teal/10 outline-none"
              />
            </div>
            {searchHint && (
              <p role="status" className="mt-2 text-xs text-alert-urgent-ink animate-pulse">
                {searchHint}
              </p>
            )}
          </form>
        </div>

        {/* Map frame: Higher radius and stronger shadow to match design */}
        <div className="relative overflow-hidden rounded-[24px] border border-map-border bg-map-land shadow-inner">
          {tilesOk ? (
            <div ref={mapRef} className="h-[380px] w-full sm:h-[520px]" />
          ) : (
            <div className="flex h-[380px] flex-col items-center justify-center gap-3 p-6 text-center sm:h-[520px]">
              <p className="text-sm font-semibold text-navy">
                Map tiles cannot load right now (offline?).
              </p>
              <p className="text-xs text-muted">
                The demo towns are still listed below.
              </p>
              <svg
                viewBox="0 0 400 200"
                className="w-full max-w-md"
                role="img"
                aria-label="Simplified map of the six demo towns in Eastern Sri Lanka"
              >
                <rect width="400" height="200" rx="12" fill="#EEF6EF" />
                <path
                  d="M0 120 Q 100 90 200 120 T 400 110"
                  fill="none"
                  stroke="#8FC7E8"
                  strokeWidth="6"
                />
                {towns.map((town, index) => {
                  const x = 40 + (index % 3) * 120;
                  const y = index < 3 ? 60 : 155;
                  return (
                    <g key={town.name}>
                      <circle cx={x} cy={y} r="7" fill={CLASS_COLORS[town.class]} stroke="#fff" strokeWidth="2" />
                      <text x={x + 12} y={y + 4} fontSize="11" fill="#073C5B">
                        {town.name}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          )}

          {/* Legend: Polished with glass effect */}
          <div className="absolute bottom-4 right-4 z-[1000] rounded-2xl border border-white/60 bg-white/90 p-4 text-xs shadow-lg backdrop-blur-md">
            <p className="mb-2 font-bold text-navy">Legend</p>
            <ul className="space-y-2">
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-full bg-teal opacity-60" />
                <span className="text-muted">Risk overlay (illustrative)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-full border-2 border-white bg-[#E8A33D] shadow-sm" />
                <span className="text-muted">Town marker</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 rounded-sm border border-navy bg-white" />
                <span className="text-muted">Shelter (placeholder)</span>
              </li>
            </ul>
          </div>
        </div>

        <p className="mt-4 text-center text-xs font-medium text-navy">
          Illustrative scenario overlay, not a measured flood extent
        </p>
        <p className="mt-1 text-center text-[11px] text-muted">
          Scenario-based demo values from the team risk index. Dataset
          coordinates are not plotted: they are synthetic and do not match
          real districts.
        </p>
      </div>
    </section>
  );
}