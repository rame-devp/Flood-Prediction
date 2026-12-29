import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";
import { longDate } from "../forecast.js";

const number = (value, digits = 0) => value.toLocaleString("en-GB", { maximumFractionDigits: digits });
const distance = (m) => (m >= 1000 ? `${number(m / 1000, 1)} km` : `${number(m)} m`);
const known = (value, show) => (value == null ? "not known" : show(value));

/** The 13 factors of the project for one village, as the AI reads them for the chosen day. */
export default function Factors({ village, weather, day }) {
  const [land, setLand] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let current = true;
    setLand(null);
    setError(null);
    api
      .villageFactors(village.gn_id)
      .then((found) => current && setLand(found))
      .catch((failed) => current && setError(failed.message));
    return () => {
      current = false;
    };
  }, [village.gn_id]);

  // the AI predicts a day from the rain of the days before it, forecast days included
  const before = weather.filter((r) => r.day < day);
  const rain = (days) => `${number(before.slice(-days).reduce((sum, r) => sum + r.mm, 0))} mm`;
  const live = [
    ["Rain in the 7 days before", rain(7)],
    ["Rain in the 30 days before", rain(30)],
    ["Past floods", `in ${number(village.flooded_pictures)} of ${number(village.pictures)} satellite pictures`],
  ];
  const fixed = land && [
    ["Elevation", known(land.elevation_m, (v) => `${number(v, 1)} m above the sea`)],
    ["Distance to river", known(land.distance_to_river_m, distance)],
    ["Drainage", known(land.hand_m, (v) => `${number(v, 1)} m above the nearest stream`)],
    ["Land cover", known(land.land_cover, (v) => ({ grass: "grassland", tree: "trees" })[v] || v)],
    ["Soil type", known(land.soil, (v) => v)],
    ["Plant cover (NDVI)", known(land.ndvi, (v) => number(v, 2))],
    ["Surface water (NDWI)", known(land.ndwi, (v) => number(v, 2))],
    ["Built-up area", known(land.built_up_pct, (v) => `${number(v, 1)}%`)],
    ["Population density", known(land.population_density_per_km2, (v) => `${number(v)} people per km²`)],
    ["Roads", known(land.distance_to_road_m, (v) => `nearest one ${distance(v)} away`)],
  ];
  const group = (title, rows) => (
    <tbody>
      <tr>
        <th scope="colgroup" colSpan={2} className="pb-1 pt-4 text-left text-xs font-medium text-muted">
          {title}
        </th>
      </tr>
      {rows.map(([name, value]) => (
        <tr key={name} className="border-t border-white/10">
          <th scope="row" className="py-1.5 pr-3 text-left font-medium text-ink">{name}</th>
          <td className="py-1.5 text-right font-semibold tabular-nums text-navy">{value}</td>
        </tr>
      ))}
    </tbody>
  );

  return (
    <div className="mt-6">
      <h4 className="font-semibold text-navy">The 13 factors behind this forecast</h4>
      <table className="w-full text-sm">
        <caption className="sr-only">
          The 13 factors for {village.name} on {longDate(day)}
        </caption>
        {group(`Live, for ${longDate(day)}`, live)}
        {fixed && group("The land itself", fixed)}
      </table>
      {!fixed && <p role="status" className="mt-2 text-sm text-muted">{error || "Loading the land factors…"}</p>}
      <p className="mt-3 text-xs leading-5 text-muted">
        The AI also reads river flow, the newest satellite pictures of this village and its neighbours, the season and more land
        facts.{" "}
        <Link to="/methodology#early-warning" className="text-ink underline underline-offset-2">
          How it works
        </Link>
      </p>
    </div>
  );
}
