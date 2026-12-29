import { useEffect, useMemo, useRef, useState } from "react";
import api from "../api.js";
import Factors from "./Factors.jsx";
import HazardMap from "./HazardMap.jsx";
import { STATUS, daysAhead, headline, longDate, monthYear, percent, shortDate, worstDay } from "../forecast.js";

const ADVICE = {
  expected: [
    "Pack documents, medicine, drinking water and a torch now.",
    "Move valuables, animals and vehicles to higher ground.",
    "Leave when officials tell you to, or earlier if water is rising.",
  ],
  alert: [
    "Keep your phone charged and follow official updates.",
    "Keep children away from rivers, canals and flooded paths.",
    "Look at this forecast again this evening.",
  ],
  none: ["Nothing special to do. The AI does miss some floods, so if water rises near you, act at once."],
};
const LEVEL_NOTE = "Level is the size of the flood. High: a quarter of the land or more under water. Medium: 5 to 25%.";
const FIRST_SHOWN = 8;

function Mark({ status }) {
  return (
    <span className="mr-1.5 inline-block h-3 w-3 rounded-[3px]" style={{ background: STATUS[status].color }} aria-hidden="true" />
  );
}

function Emergency() {
  return (
    <p className="text-sm text-ink">
      In danger, call{" "}
      <a href="tel:117" className="font-bold text-navy underline underline-offset-4">
        117
      </a>
      , the Disaster Management Centre's 24-hour line.
    </p>
  );
}

function VillageRow({ place, now, onPick }) {
  return (
    <li>
      <button
        type="button"
        onClick={() => onPick(place)}
        className="flex min-h-12 w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left hover:bg-white/5"
      >
        <span className="min-w-0">
          <span className="block break-words font-semibold text-navy">{place.name}</span>
          <span className="block text-xs text-muted">
            {place.ds_division}, {place.district}
          </span>
        </span>
        {now ? (
          <span className="shrink-0 text-right">
            <span className="block text-sm font-semibold text-navy">
              <Mark status={now.status} />
              {STATUS[now.status].label}
            </span>
            <span className="block text-xs tabular-nums text-ink">
              {percent(now.chance)} chance{now.status !== "none" && `, ${now.level} level`}
            </span>
          </span>
        ) : (
          <span className="shrink-0 text-xs text-muted">no AI forecast</span>
        )}
      </button>
    </li>
  );
}

function RainBars({ rain, town, today }) {
  const most = Math.max(20, ...rain.map((r) => r.mm));
  return (
    <figure className="mt-6">
      <figcaption className="text-sm text-ink">
        Rain at {town}, the nearest weather point, in mm a day
      </figcaption>
      <ol className="mt-3 flex h-32 items-end gap-1">
        {rain.map((r) => (
          <li
            key={r.day}
            title={`${longDate(r.day)}: ${r.mm} mm${r.day >= today ? " (forecast)" : ""}`}
            className="flex h-full flex-1 flex-col items-center justify-end gap-1"
          >
            <span className="text-[11px] leading-none tabular-nums text-ink">{Math.round(r.mm)}</span>
            <span
              className={`w-full max-w-7 rounded-t ${r.day >= today ? "bg-lilac" : "bg-steel"}`}
              style={{ height: `${Math.max(2, (r.mm / most) * 68)}%` }}
            />
            <span className="text-[11px] leading-none tabular-nums text-muted">{Number(r.day.slice(-2))}</span>
          </li>
        ))}
      </ol>
      <p className="mt-2 flex gap-4 text-xs text-muted">
        <span>
          <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-[2px] bg-steel" aria-hidden="true" />
          past days
        </span>
        <span>
          <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-[2px] bg-lilac" aria-hidden="true" />
          forecast
        </span>
      </p>
    </figure>
  );
}

function VillageDetail({ place, village, days, picked, weather, today, onBack, onOpenRecord }) {
  const heading = useRef(null);
  useEffect(() => heading.current.focus(), [place.gn_id]); // also scrolls to it when it is off screen
  const now = village?.days[picked.index];

  return (
    <div>
      <button type="button" onClick={onBack} className="text-sm font-semibold text-lilac underline-offset-4 hover:underline">
        Back to the list
      </button>
      <h3 ref={heading} tabIndex={-1} className="mt-4 text-xl font-bold text-navy outline-none">
        {place.name || "Unnamed village"}
      </h3>
      {place.ds_division && (
        <p className="text-sm text-muted">
          {place.ds_division} DS division, {place.district} district
        </p>
      )}

      {!village && (
        <p className="mt-4 text-sm leading-6 text-ink">
          No AI forecast here. Buildings, trees or too little open land hide the water from the satellite's radar, so the AI
          has nothing to learn from. This does not mean the village is safe.
        </p>
      )}

      {village && (
        <>
          <table className="mt-4 w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th scope="col" className="py-1.5 pl-2 font-medium">Day</th>
                <th scope="col" className="py-1.5 font-medium">Flooding</th>
                <th scope="col" className="py-1.5 font-medium">Level</th>
                <th scope="col" className="py-1.5 pr-2 text-right font-medium">Chance</th>
              </tr>
            </thead>
            <tbody>
              {days.map((d) => {
                const at = village.days[d.index];
                return (
                  <tr key={d.day} className={`border-t border-white/10 ${d === picked ? "bg-white/5" : ""}`}>
                    <th scope="row" className="py-2 pl-2 text-left font-medium text-ink">
                      {d.name} <span className="block font-normal text-muted sm:inline">{shortDate(d.day)}</span>
                    </th>
                    <td className="py-2 pr-3 font-semibold text-navy">
                      <Mark status={at.status} />
                      {STATUS[at.status].short}
                    </td>
                    <td className="py-2 text-ink">{at.level}</td>
                    <td className="py-2 pr-2 text-right font-semibold tabular-nums text-navy">{percent(at.chance)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">{LEVEL_NOTE}</p>
          <p className="mt-3 text-sm leading-6 text-ink">
            Last satellite picture, {longDate(village.last_picture)}:{" "}
            {village.last_flooded_share >= 0.005
              ? `${percent(village.last_flooded_share)} of the land the radar can see was flooded.`
              : "no flooding seen."}
          </p>

          <div className="mt-5 rounded-xl bg-white/5 p-4">
            <h4 className="font-semibold text-navy">What to do</h4>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm leading-6 text-ink">
              {ADVICE[now.status].map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <div className="mt-3">
              <Emergency />
            </div>
          </div>

          <RainBars rain={weather.slice(-11)} town={village.town} today={today} />
          <Factors village={village} weather={weather} day={picked.day} />
        </>
      )}

      {place.ds_division && (
        <button type="button" onClick={() => onOpenRecord(place.gn_id)} className="ghost-button mt-6 min-h-11 px-5 text-sm">
          See its flood record since 2015
        </button>
      )}
    </div>
  );
}

function Trust({ test, past }) {
  const rows = [
    ["1 day ahead", "1_days_ahead"],
    ["2 days ahead", "2_days_ahead"],
    ["3 days ahead", "3_days_ahead"],
    ["Simple guess", "simple_guess"],
  ];
  const ten = (share) => Math.round(share * 10);
  const overall = test.all["3_days_ahead"];
  const region = test.region_3_days_ahead;
  const alerts = overall.found + overall.false_alarms - overall.expected;
  const period = `${monthYear(test.from)} to ${monthYear(test.to)}`;
  const cell = "py-2 text-right tabular-nums text-navy";
  return (
    <div className="mt-14 grid gap-10 lg:grid-cols-[1.35fr_1fr]">
      <div className="min-w-0">
        <h3 className="text-xl font-bold text-navy">How far can you trust it?</h3>
        <p className="mt-3 max-w-[65ch] text-base leading-7 text-ink">
          We tested the AI on every satellite picture from {period}, giving it only what was known three days before:
        </p>
        <ul className="mt-2 max-w-[65ch] list-disc space-y-1.5 pl-5 text-base leading-7 text-ink">
          <li>
            It expected flooding in 3 or more villages on {region.dates_with_3_or_more_expected} dates. On{" "}
            {region.of_these_with_3_or_more_flooded === region.dates_with_3_or_more_expected && "all "}
            {region.of_these_with_3_or_more_flooded} of them, 3 or more villages flooded.
          </li>
          <li>
            Where it said "flooding expected", {ten(overall.expected_flooded / overall.expected)} of every 10 villages flooded.
            Where it said "on alert", {ten((overall.found - overall.expected_flooded) / alerts)} of every 10.
          </li>
          <li>
            {ten(1 - overall.found_share)} of every 10 village floods came without a warning. If water rises near you, act at once.
          </li>
        </ul>
        <div className="mt-5">
          <table className="w-full table-fixed text-sm">
            <caption className="sr-only">Test results of the early warning</caption>
            <thead>
              <tr className="align-bottom text-xs text-muted">
                <td className="w-[28%]" />
                <th scope="colgroup" colSpan={2} className="pb-1 pl-3 text-right font-medium">{period}</th>
                <th scope="colgroup" colSpan={2} className="pb-1 pl-3 text-right font-medium">December 2026 only</th>
              </tr>
              <tr className="border-b border-white/15 align-bottom text-xs text-muted">
                <th scope="col" className="pb-2 text-left font-medium">Forecast made</th>
                {["Caught", "False alarms", "Caught", "False alarms"].map((name, i) => (
                  <th key={i} scope="col" className="pb-2 text-right font-medium">{name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, key]) => (
                <tr key={key} className="border-b border-white/10">
                  <th scope="row" className="py-2 pr-4 text-left font-medium text-ink">{label}</th>
                  {[test.all[key], test.december_2026[key]].flatMap((r, i) => [
                    <td key={`c${i}`} className={cell}>{percent(r.found_share)}</td>,
                    <td key={`f${i}`} className={cell}>{percent(r.false_alarm_share)}</td>,
                  ])}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-xs leading-5 text-muted">
          Caught: share of flooded villages that were expected to flood or on alert. False alarms: share of those warnings
          where no flood followed. Simple guess: every village stays as the last satellite picture showed it.
        </p>
      </div>

      <div>
        <h3 className="text-xl font-bold text-navy">Checked against the satellite</h3>
        <p className="mt-3 text-base leading-7 text-ink">
          Every new satellite picture is compared with the forecasts this site made before it.
        </p>
        {past.length ? (
          <ul className="mt-4 divide-y divide-white/10 text-sm text-ink">
            {past.slice(-6).reverse().map((c) => (
              <li key={c.issued + c.day} className="py-2.5">
                <b className="text-navy">{longDate(c.day)}</b>, forecast {c.days_ahead} day{c.days_ahead > 1 ? "s" : ""} earlier:{" "}
                {c.flooded ? `${c.found} of ${c.flooded} flooded villages caught` : "no village flooded"}, {c.false_alarms} false
                alarms.
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-4 text-sm leading-6 text-muted">
            The first comparison appears here by itself, once a picture arrives for a day this site has forecast.
          </p>
        )}
      </div>
    </div>
  );
}

/** What the visitor sees while there is no forecast to show. */
function Waiting({ data, error }) {
  let text = "Loading the forecast…";
  if (error && !data) text = `The forecast could not load. ${error}`;
  else if (data?.updating) text = "The AI is making a new forecast. This takes one to two minutes, and it will appear here by itself.";
  else if (data)
    text = [
      data.forecast ? `The last forecast, from ${longDate(data.forecast.days[0])}, is out of date.` : "There is no forecast yet.",
      "A new one needs the internet, for the rain and river data.",
      data.problem,
    ].join(" ");
  return (
    <div role="status" className="card mt-8 grid min-h-64 place-items-center p-8 text-center">
      <p className="max-w-md text-base leading-7 text-ink">{text}</p>
    </div>
  );
}

/** The AI early warning: today and the next three days for every village the radar can judge. */
export default function EarlyWarning({ live, onOpenRecord }) {
  const { data, error } = live;
  const forecast = data?.forecast;
  const days = useMemo(() => daysAhead(data), [data]);
  const [shapes, setShapes] = useState(null);
  const [mapError, setMapError] = useState(false);
  const [pickedDay, setPickedDay] = useState(null);
  const [place, setPlace] = useState(null);
  const [query, setQuery] = useState("");
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    api.hazardMap().then(setShapes).catch(() => setMapError(true));
  }, []);

  const picked = days.find((d) => d.day === pickedDay) || (days.length ? worstDay(days) : null);
  const index = picked?.index;
  const outlook = useMemo(
    () => (index === undefined ? {} : Object.fromEntries(forecast.villages.map((v) => [v.gn_id, v.days[index]]))),
    [forecast, index]
  );
  const watch = useMemo(
    () =>
      (index === undefined ? [] : forecast.villages)
        .filter((v) => v.days[index].status !== "none")
        .sort((a, b) => b.days[index].chance - a.days[index].chance),
    [forecast, index]
  );
  const areas = useMemo(() => {
    const count = {};
    for (const v of watch) count[v.ds_division] = (count[v.ds_division] || 0) + 1;
    return Object.keys(count).sort((a, b) => count[b] - count[a]).slice(0, 3);
  }, [watch]);

  const term = query.trim().toLowerCase();
  const found = useMemo(
    () =>
      term.length < 2
        ? []
        : (shapes?.features || [])
            .map((f) => f.properties)
            .filter((p) => p.name && `${p.name} ${p.ds_division} ${p.district}`.toLowerCase().includes(term))
            .slice(0, 8),
    [shapes, term]
  );

  function pick(next) {
    setPlace(next);
    setQuery("");
  }

  const made = forecast && new Date(forecast.issued_at);
  const madeDay = forecast?.issued_at.slice(0, 10);
  const total = forecast?.villages.length;

  return (
    <section id="forecast" className="mx-auto max-w-[1280px] px-5 pt-20 sm:px-8 sm:pt-28">
      <h2 className="font-display max-w-4xl text-balance text-[2.4rem] leading-[1.05] text-navy sm:text-[3.6rem]" aria-live="polite">
        {picked ? headline(picked) : "Village flood forecast for the next 3 days"}
      </h2>

      {!picked && <Waiting data={data} error={error} />}

      {picked && (
        <>
          <p className="mt-5 max-w-[68ch] text-base leading-7 text-ink">
            {areas.length > 0 &&
              `Most of these villages are in ${areas.length > 1 ? `${areas.slice(0, -1).join(", ")} and ${areas.at(-1)}` : areas[0]}. `}
            The AI made this forecast {madeDay === data.today ? "today" : `on ${longDate(madeDay)}`} at{" "}
            {made.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })} from{" "}
            {forecast.rain_measured_until && `the rain measured up to ${forecast.rain_measured_until.slice(11)}, `}the rain
            forecast, river flow and the flood picture of {longDate(forecast.latest_satellite_picture)}. It makes a new one every
            3 hours, every 30 minutes while it rains, and at once when rain starts.
          </p>
          {data.updating && <p role="status" className="mt-2 text-sm text-muted">Updating now…</p>}
          {data.problem && !data.updating && (
            <p role="status" className="mt-2 text-sm text-warn">
              {data.problem} Until then you see the last saved forecast.
            </p>
          )}

          <div className="mt-8 grid grid-cols-2 gap-2 lg:grid-cols-4" role="group" aria-label="Forecast day">
            {days.map((d) => (
              <button
                key={d.day}
                type="button"
                aria-pressed={d === picked}
                onClick={() => setPickedDay(d.day)}
                className={`rounded-2xl border p-4 text-left transition-colors ${
                  d === picked ? "border-lilac bg-lilac/15" : "border-map-border hover:border-white/40"
                }`}
              >
                <span className="block font-semibold text-navy">{d.name}</span>
                <span className="block text-xs text-muted">{longDate(d.day)}</span>
                <span className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm tabular-nums text-ink">
                  <span className="whitespace-nowrap">
                    <Mark status="expected" />
                    {d.expected} expected
                  </span>
                  <span className="whitespace-nowrap">
                    <Mark status="alert" />
                    {d.alert} on alert
                  </span>
                </span>
              </button>
            ))}
          </div>

          <div className="mt-8 grid gap-8 lg:grid-cols-[1.15fr_1fr]">
            <div className="order-2 min-w-0 lg:sticky lg:top-24 lg:order-1 lg:self-start">
              {mapError && <p role="alert" className="mb-3 text-sm text-danger">The village map could not load. Reload the page to try again.</p>}
              <HazardMap shapes={shapes} outlook={outlook} rain={live.now?.rain} selectedId={place?.gn_id} onSelect={pick} />
            </div>

            <div id="villages" className="order-1 min-w-0 lg:order-2">
              <label htmlFor="village-search" className="block text-sm font-semibold text-navy">
                Find a village
              </label>
              <input
                id="village-search"
                type="search"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Village, DS division or district"
                autoComplete="off"
                className="field mt-2 min-h-11 w-full rounded-xl px-3 text-base placeholder:text-muted sm:text-sm"
              />

              <div className="mt-5">
                {term.length >= 2 ? (
                  <ul aria-label="Matching villages">
                    {found.map((p) => (
                      <VillageRow key={p.gn_id} place={p} now={outlook[p.gn_id]} onPick={pick} />
                    ))}
                    {!found.length && <li className="px-3 py-2 text-sm text-muted">No village matches "{query.trim()}".</li>}
                  </ul>
                ) : place ? (
                  <VillageDetail
                    place={place}
                    village={forecast.villages.find((v) => v.gn_id === place.gn_id)}
                    days={days}
                    picked={picked}
                    weather={forecast.weather[forecast.villages.find((v) => v.gn_id === place.gn_id)?.town]}
                    today={data.today}
                    onBack={() => setPlace(null)}
                    onOpenRecord={onOpenRecord}
                  />
                ) : watch.length ? (
                  <>
                    <h3 className="text-lg font-bold text-navy">Villages to watch</h3>
                    <p className="text-sm text-muted">
                      Highest chance first. {LEVEL_NOTE} Open a village for its next days and what to do.
                    </p>
                    <ul className={`mt-3 divide-y divide-white/10 ${showAll ? "max-h-[560px] overflow-y-auto" : ""}`}>
                      {(showAll ? watch : watch.slice(0, FIRST_SHOWN)).map((v) => (
                        <VillageRow key={v.gn_id} place={v} now={v.days[index]} onPick={pick} />
                      ))}
                    </ul>
                    {watch.length > FIRST_SHOWN && (
                      <button
                        type="button"
                        onClick={() => setShowAll((all) => !all)}
                        className="ghost-button mt-4 min-h-11 px-5 text-sm"
                      >
                        {showAll ? "Show fewer" : `Show all ${watch.length}`}
                      </button>
                    )}
                    <div className="mt-5">
                      <Emergency />
                    </div>
                  </>
                ) : (
                  <p className="text-base leading-7 text-ink">
                    No flooding expected in the {total} villages the AI can judge. It does miss some floods, so if water rises
                    near you, act at once.
                  </p>
                )}
              </div>
            </div>
          </div>
        </>
      )}

      {data?.test && <Trust test={data.test} past={forecast?.past_forecasts || []} />}
    </section>
  );
}
