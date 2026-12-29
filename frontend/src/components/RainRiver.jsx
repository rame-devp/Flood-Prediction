import { useState } from "react";
import { fullDate, longDate, shortDate } from "../forecast.js";

const mm = (value) => Math.round(value).toLocaleString("en-GB");

/** One of the two plots: its unit, three grid lines and whatever is drawn in it. */
function Plot({ title, top, children }) {
  return (
    <div className="mt-6">
      <p className="text-xs text-muted">{title}</p>
      <div className="mt-2 flex h-36 gap-2 sm:h-44">
        <div className="flex w-9 shrink-0 flex-col justify-between text-right text-[11px] leading-none tabular-nums text-muted" aria-hidden="true">
          <span>{mm(top)}</span>
          <span>{mm(top / 2)}</span>
          <span>0</span>
        </div>
        <div className="relative my-[5px] min-w-0 flex-1 border-y border-white/15 before:absolute before:inset-x-0 before:top-1/2 before:border-t before:border-white/10">
          {children}
        </div>
      </div>
    </div>
  );
}

/** The live weather the AI reads: rain and river flow at one town for the last 30 days, and the rain of the next 3. */
export default function RainRiver({ live }) {
  const { forecast } = live.data || {};
  const towns = Object.keys(forecast?.weather || {});
  const [picked, setPicked] = useState(null);
  const [at, setAt] = useState(null);
  if (!towns.length) return null; // the forecast section above says why nothing is there yet

  const town = picked || towns[0];
  const rows = forecast.weather[town];
  const start = rows.findIndex((r) => r.day === forecast.days[0]); // the day the forecast was made
  const sum = (list) => list.reduce((total, r) => total + r.mm, 0);
  const past = rows.slice(0, start); // river flow is only known up to yesterday
  const mostRain = Math.max(20, ...rows.map((r) => r.mm));
  const mostFlow = Math.max(1, ...past.map((r) => r.river)) * 1.1;
  const x = (i) => ((i + 0.5) / rows.length) * 100;
  const line = past.map((r, i) => `${i ? "L" : "M"}${x(i)},${100 - (r.river / mostFlow) * 100}`).join("");
  const shown = at === null ? null : rows[at];

  function follow(event) {
    const box = event.currentTarget.getBoundingClientRect();
    const left = box.left + 44; // the numbers beside the plots
    const i = Math.floor(((event.clientX - left) / (box.right - left)) * rows.length);
    setAt(i >= 0 && i < rows.length ? i : null);
  }
  const marker = at !== null && (
    <span className="pointer-events-none absolute inset-y-0 w-px bg-white/50" style={{ left: `${x(at)}%` }} aria-hidden="true" />
  );

  return (
    <section id="rivers" className="mx-auto max-w-[1280px] px-5 pt-24 sm:px-8 sm:pt-32">
      <h2 className="font-display max-w-4xl text-balance text-[2.4rem] leading-[1.05] text-navy sm:text-[3.6rem]">
        {town}: {mm(sum(past))} mm of rain in 30 days, {mm(sum(rows.slice(start)))} mm more by {longDate(rows.at(-1).day)}
      </h2>
      <p className="mt-5 max-w-[68ch] text-base leading-7 text-ink">
        This is the live weather the AI reads before every forecast. Choose one of the six weather points.
      </p>

      <div className="mt-6 flex flex-wrap gap-2" role="group" aria-label="Weather point">
        {towns.map((name) => (
          <button
            key={name}
            type="button"
            aria-pressed={name === town}
            onClick={() => setPicked(name)}
            className={`min-h-10 rounded-full border px-4 text-sm font-semibold transition-colors ${
              name === town ? "border-lilac bg-lilac/20 text-navy" : "border-map-border text-ink hover:border-white/40"
            }`}
          >
            {name}
          </button>
        ))}
      </div>

      <div className="mt-6" onPointerMove={follow} onPointerDown={follow} onPointerLeave={() => setAt(null)}>
        <p className="min-h-6 text-sm tabular-nums text-ink">
          {shown ? (
            <>
              <b className="text-navy">{fullDate(shown.day)}</b>: {shown.mm} mm of rain
              {at >= start ? " expected" : `, river ${shown.river} m³/s`}
            </>
          ) : (
            "Point at a day to read its numbers."
          )}
        </p>
        <Plot title="Rain, mm a day" top={mostRain}>
          <div className="flex h-full items-end">
            {rows.map((r, i) => (
              <span key={r.day} className="flex h-full flex-1 items-end px-px">
                <span
                  className={`w-full rounded-t-[3px] ${i >= start ? "bg-lilac" : "bg-steel"} ${at === i ? "brightness-125" : ""}`}
                  style={{ height: `${(r.mm / mostRain) * 100}%` }}
                />
              </span>
            ))}
          </div>
          {marker}
        </Plot>
        <Plot title="River flow near the town, m³/s, up to yesterday" top={mostFlow}>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full" aria-hidden="true">
            <path d={line} fill="none" stroke="#8fb4d9" strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          </svg>
          {marker}
        </Plot>
        <div className="relative ml-11 mt-2 h-4 text-[11px] leading-none tabular-nums text-muted" aria-hidden="true">
          {rows.map(
            (r, i) =>
              (start - i) % 7 === 0 && (
                <span key={r.day} className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${x(i)}%` }}>
                  {shortDate(r.day)}
                </span>
              )
          )}
        </div>
      </div>

      <p className="mt-4 flex flex-wrap gap-x-5 gap-y-2 text-xs text-ink">
        <span>
          <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-[2px] bg-steel" aria-hidden="true" />
          rain that fell
        </span>
        <span>
          <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-[2px] bg-lilac" aria-hidden="true" />
          rain expected, today included
        </span>
        <span>
          <span className="mr-1.5 inline-block h-0.5 w-4 bg-sky align-middle" aria-hidden="true" />
          river flow
        </span>
      </p>
      <details className="mt-4 text-sm text-ink">
        <summary className="cursor-pointer font-semibold text-lilac">Show the numbers as a table</summary>
        <div className="mt-3 max-h-80 max-w-lg overflow-y-auto">
          <table className="w-full">
            <thead>
              <tr className="text-xs text-muted">
                <th scope="col" className="py-1.5 text-left font-medium">Day</th>
                <th scope="col" className="py-1.5 text-right font-medium">Rain, mm</th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">River, m³/s</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={r.day} className="border-t border-white/10 tabular-nums">
                  <th scope="row" className="py-1.5 text-left font-medium">
                    {fullDate(r.day)}
                    {i >= start && " (expected)"}
                  </th>
                  <td className="py-1.5 text-right">{r.mm}</td>
                  <td className="py-1.5 pr-3 text-right">{i < start ? r.river : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="mt-4 max-w-[75ch] text-xs leading-5 text-muted">
        Rain joins what the weather satellites measured with the weather model of Open-Meteo. River flow is the GloFAS model, not
        a gauge reading.
      </p>
    </section>
  );
}
