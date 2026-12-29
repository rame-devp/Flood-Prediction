import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { STATUS, percent } from "../forecast.js";

const MODES = {
  forecast: { label: "AI forecast" },
  rain: { label: "Rain now" },
  flooded_share: { label: "Past floods", legend: "Share of the land seen flooded by satellite since 2015" },
  p_flood: { label: "Flood-prone land", legend: "Average flood probability of the land, from the severity model" },
};
// One blue, dark to light, for the "how much" layers. Warning colours stay reserved for the forecast.
const BLUES = ["#deeefb", "#a6caeb", "#74a2cc", "#4f7aa1", "#365573"];
const SHARE = [[0.5, "50% or more"], [0.25, "25 to 50%"], [0.1, "10 to 25%"], [0.02, "2 to 10%"], [0, "under 2%"]];
const RAIN = [[10, "10 mm or more"], [5, "5 to 10 mm"], [2.5, "2.5 to 5 mm"], [1, "1 to 2.5 mm"], [0.1, "under 1 mm"]];
const NO_FORECAST = "#7d93a6";
const DRY = "#232b36";

/** The number a "how much" layer shows for one place; null where there is none. */
function amount(p, { mode, rain }) {
  if (mode !== "rain") return p[mode] ?? null;
  return rain && p.ds_division ? rain.villages[p.gn_id] || 0 : null; // only named villages have a measuring point
}

function styleOf(p, context) {
  const { mode, outlook, selectedId } = context;
  const chosen = p.gn_id === selectedId;
  const line = (color, weight) => (chosen ? { color: "#ffffff", weight: 3 } : { color, weight });
  if (mode === "forecast") {
    const status = outlook[p.gn_id]?.status;
    if (!status) return { ...line(NO_FORECAST, 0.6), fillOpacity: 0 };
    const { color } = STATUS[status];
    const fill = { fillColor: color, fillOpacity: status === "none" ? 0.5 : 0.8 };
    // a thick outline in its own colour keeps small villages visible on the whole-region view
    return status === "expected" ? { ...line(color, 1.8), ...fill } : { ...line("#0a0b10", 0.5), ...fill };
  }
  const value = amount(p, context);
  if (value === null) return { ...line(NO_FORECAST, 0.6), fillOpacity: 0 };
  const step = (mode === "rain" ? RAIN : SHARE).findIndex(([min]) => value >= min);
  return { ...line("#0a0b10", 0.5), fillColor: BLUES[step] || DRY, fillOpacity: 0.75 };
}

function hint(p, context) {
  const { mode, outlook } = context;
  const node = document.createElement("span"); // text node, so names are never read as HTML
  const at = outlook[p.gn_id];
  const value = amount(p, context);
  let text = mode === "forecast" ? "no AI forecast" : "no data";
  if (mode === "rain" && value !== null) text = value ? `${value} mm of rain an hour` : "no rain now";
  else if (mode !== "forecast" && value !== null) text = percent(value);
  else if (mode === "forecast" && at) text = `${STATUS[at.status].label}, ${percent(at.chance)} chance`;
  node.textContent = `${p.name || "Unnamed village"}: ${text}`;
  return node;
}

function Swatch({ color, outline, children }) {
  return (
    <li className="flex items-center gap-2">
      <span
        className="h-3.5 w-3.5 shrink-0 rounded-[3px] border"
        style={{ background: color || "transparent", borderColor: outline || "transparent" }}
        aria-hidden="true"
      />
      {children}
    </li>
  );
}

/**
 * Every GN division on one map: the AI forecast for the chosen day, the rain falling now, or the two
 * layers from the satellite record. `outlook` maps gn_id to {status, level, chance}. The shapes come from
 * this laptop, so they still show when the street map cannot load.
 */
export default function HazardMap({ shapes, outlook, rain, selectedId, onSelect }) {
  const boxRef = useRef(null);
  const mapRef = useRef(null);
  const layerRef = useRef(null);
  const moved = useRef(false);
  const [mode, setMode] = useState("forecast");
  const [tilesOk, setTilesOk] = useState(true);
  const view = useRef({});
  view.current = { mode, outlook, rain, selectedId, onSelect };

  useEffect(() => {
    const map = L.map(boxRef.current, {
      center: [7.75, 81.4],
      zoom: 8,
      scrollWheelZoom: false,
      dragging: !L.Browser.mobile, // one finger scrolls the page on phones; two fingers move the map
      preferCanvas: true,
      zoomSnap: 0.5, // fits the tall, narrow region better than whole zoom steps
    });
    mapRef.current = map;
    let loaded = 0;
    let failed = 0;
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      className: "storm-tiles",
    })
      .on("tileload", () => {
        loaded += 1;
        setTilesOk(true);
      })
      .on("tileerror", () => {
        failed += 1;
        if (!loaded && failed >= 4) setTilesOk(false); // one failed tile is normal
      })
      .addTo(map);
    return () => map.remove();
  }, []);

  useEffect(() => {
    if (!shapes) return undefined;
    const layer = L.geoJSON(shapes, {
      onEachFeature: (feature, shape) =>
        shape
          .on("click", () => view.current.onSelect(feature.properties))
          .bindTooltip(() => hint(feature.properties, view.current), { sticky: true }),
    }).addTo(mapRef.current);
    layerRef.current = layer;
    mapRef.current.fitBounds(layer.getBounds(), { padding: [6, 6] });
    return () => layer.remove();
  }, [shapes]);

  useEffect(() => {
    layerRef.current?.eachLayer((shape) => {
      const p = shape.feature.properties;
      shape.setStyle(styleOf(p, view.current));
      if (mode === "forecast" && outlook[p.gn_id]?.status === "expected") shape.bringToFront();
    });
  }, [shapes, mode, outlook, selectedId, rain?.taken]);

  // Go to the chosen village, and back to the whole region when it is closed.
  useEffect(() => {
    if (!layerRef.current || (selectedId == null && !moved.current)) return;
    moved.current = true;
    let target = layerRef.current;
    target.eachLayer((shape) => {
      if (shape.feature.properties.gn_id === selectedId) target = shape.bringToFront();
    });
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    mapRef.current.flyToBounds(target.getBounds(), { maxZoom: 12, padding: [6, 6], duration: 0.6, animate: !still });
  }, [selectedId]);

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="What the map shows">
        {Object.entries(MODES).map(([value, { label }]) => (
          <button
            key={value}
            type="button"
            onClick={() => setMode(value)}
            aria-pressed={mode === value}
            className={`min-h-10 rounded-full border px-4 text-sm font-semibold transition-colors ${
              mode === value ? "border-lilac bg-lilac/20 text-navy" : "border-map-border text-ink hover:border-white/40"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div
        ref={boxRef}
        role="region"
        aria-label="Map of villages. The same information is in the list and the search next to it."
        className="isolate h-[420px] w-full border border-map-border sm:h-[600px] lg:h-[clamp(420px,calc(100vh-230px),680px)]"
      />

      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-xs text-ink">
        {mode === "forecast" ? (
          <>
            {Object.values(STATUS).map(({ color, label, meaning }) => (
              <Swatch key={label} color={color}>
                <span>
                  <b className="text-navy">{label}</b>: {meaning}
                </span>
              </Swatch>
            ))}
            <Swatch outline={NO_FORECAST}>No AI forecast: radar cannot see flooding here</Swatch>
          </>
        ) : (
          <>
            <li className="w-full text-muted">
              {MODES[mode].legend ||
                (rain
                  ? `Rain measured by satellite at ${rain.taken.slice(11)}, in mm an hour`
                  : "The newest rain picture has not arrived. It needs the internet.")}
            </li>
            {(mode === "rain" ? RAIN : SHARE).map(([min, label], i) => (
              <Swatch key={min} color={BLUES[i]}>
                {label}
              </Swatch>
            ))}
            {mode === "rain" && (
              <Swatch color={DRY} outline={NO_FORECAST}>
                no rain
              </Swatch>
            )}
            <Swatch outline={NO_FORECAST}>no data</Swatch>
          </>
        )}
      </ul>
      {!tilesOk && (
        <p role="status" className="mt-2 text-xs text-warn">
          The street map could not load: there is no internet, or this network blocks it. The villages and their forecast work
          without it.
        </p>
      )}
    </div>
  );
}
