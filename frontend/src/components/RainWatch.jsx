import { useEffect, useRef, useState } from "react";
import { shortDate } from "../forecast.js";

const DISTRICTS = ["Ampara", "Batticaloa", "Trincomalee"];
const CHOICE = "floodguard-alerts"; // where to alert about: "all" or a district. Nothing saved = off.
const FIRST_SHOWN = 3;

const and = (names) => (names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0]);
const when = (time, today) =>
  `${time.slice(0, 10) === today ? "Today" : shortDate(time.slice(0, 10))}, ${time.slice(11, 16)}`;

function saved() {
  try {
    return localStorage.getItem(CHOICE);
  } catch {
    return null;
  }
}

function headline(rain) {
  if (!rain) return "Watching the rain over the East";
  const wet = rain.districts.filter((d) => d.raining).map((d) => d.name);
  if (wet.length) return `Raining now in ${and(wet)} ${wet.length > 1 ? "districts" : "district"}`;
  const villages = rain.districts.reduce((sum, d) => sum + d.villages_with_rain, 0);
  return villages ? `Rain in ${villages} ${villages > 1 ? "villages" : "village"} right now` : "No rain over the East right now";
}

/** Browser notifications for new alerts, for the whole East or one district. */
function AlertSwitch({ area, setArea }) {
  const [wanted, setWanted] = useState(area || "all");
  const [problem, setProblem] = useState(null);

  function save(next) {
    setArea(next);
    try {
      if (next) localStorage.setItem(CHOICE, next);
      else localStorage.removeItem(CHOICE);
    } catch {
      /* private mode: the choice lasts until the page is closed */
    }
  }

  async function turnOn() {
    if (!("Notification" in window)) return setProblem("This browser cannot show notifications.");
    if ((await Notification.requestPermission()) !== "granted")
      return setProblem("Notifications are blocked for this site. Allow them in the browser's site settings, then try again.");
    setProblem(null);
    save(wanted);
    new Notification("Flood alerts are on", { body: "You will hear from FloodGuard while this page is open.", tag: "on" });
  }

  return (
    <div className="mt-5">
      <label className="block text-sm text-ink" htmlFor="alert-area">
        Alert me about
      </label>
      <div className="mt-2 flex flex-wrap gap-2">
        <select
          id="alert-area"
          value={wanted}
          onChange={(event) => {
            setWanted(event.target.value);
            if (area) save(event.target.value);
          }}
          className="field min-h-11 rounded-xl px-3 text-base sm:text-sm"
        >
          <option value="all">the whole East</option>
          {DISTRICTS.map((name) => (
            <option key={name} value={name}>
              {name} district
            </option>
          ))}
        </select>
        {area ? (
          <button type="button" onClick={() => save(null)} className="ghost-button min-h-11 px-5 text-sm">
            Turn off alerts
          </button>
        ) : (
          <button type="button" onClick={turnOn} className="pill-button min-h-11 px-5 text-sm">
            Turn on alerts
          </button>
        )}
      </div>
      <p role="status" className={`mt-2 text-sm ${problem ? "text-warn" : "text-muted"}`}>
        {problem || (area && "Alerts are on. Keep this page open, it also works in the background.")}
      </p>
    </div>
  );
}

/** Rain falling now, measured by satellite, and the alerts the system sends when rain or a flood is on its way. */
export default function RainWatch({ live }) {
  const { now, error } = live;
  const rain = now?.rain;
  const alerts = now?.alerts;
  const [area, setArea] = useState(saved);
  const [fresh, setFresh] = useState([]);
  const [showAll, setShowAll] = useState(false);
  const seen = useRef(null);

  // Alerts that arrive while the page is open are shown at once; older ones only stand in the list.
  useEffect(() => {
    if (!alerts) return;
    const added = seen.current ? alerts.filter((a) => !seen.current.has(a.id)) : [];
    seen.current = new Set(alerts.map((a) => a.id));
    if (!added.length) return;
    setFresh(added);
    if (area && "Notification" in window && Notification.permission === "granted")
      added
        .filter((a) => area === "all" || a.district === area)
        .forEach((a) => new Notification(a.title, { body: a.text, tag: a.id }));
  }, [alerts, area]);

  return (
    <section id="live" className="mx-auto max-w-[1280px] px-5 pt-20 sm:px-8 sm:pt-28">
      <h2 className="font-display max-w-4xl text-balance text-[2.4rem] leading-[1.05] text-navy sm:text-[3.6rem]" aria-live="polite">
        {headline(rain)}
      </h2>

      <div className="mt-8 grid gap-10 lg:grid-cols-[1.15fr_1fr]">
        <div className="min-w-0">
          {rain ? (
            <table className="w-full text-sm">
              <caption className="sr-only">Rain in each district now</caption>
              <thead>
                <tr className="border-b border-white/15 text-xs text-muted">
                  <th scope="col" className="py-2 text-left font-medium">District</th>
                  <th scope="col" className="py-2 text-left font-medium">Villages with rain</th>
                  <th scope="col" className="py-2 text-left font-medium">Heaviest now</th>
                </tr>
              </thead>
              <tbody>
                {rain.districts.map((d) => (
                  <tr key={d.name} className="border-b border-white/10 align-top">
                    <th scope="row" className="py-3 pr-3 text-left text-base font-semibold text-navy">{d.name}</th>
                    <td className="py-3 pr-3 tabular-nums text-ink">
                      <b className="text-navy">{d.villages_with_rain}</b> of {d.villages}
                    </td>
                    <td className="py-3 text-ink">
                      {d.heaviest ? (
                        <>
                          <b className="tabular-nums text-navy">{d.heaviest} mm an hour</b>
                          <span className="block break-words">{d.heaviest_at}</span>
                        </>
                      ) : (
                        "dry"
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p role="status" className="text-base leading-7 text-ink">
              {error && !now
                ? `The live data could not load. ${error}`
                : now
                  ? "The newest rain picture has not arrived. It needs the internet, and appears here by itself."
                  : "Loading the rain…"}
            </p>
          )}
          <p className="mt-4 max-w-[65ch] text-sm leading-6 text-ink">
            {rain && `Weather satellites measured this at ${rain.taken.slice(11)}. A village counts from 1 mm an hour. `}
            A new picture is taken every 10 minutes and reaches this site about 15 to 20 minutes later. As soon as rain starts
            in a district, the AI predicts again and sends an alert.
          </p>
        </div>

        <div className="min-w-0">
          <h3 className="text-xl font-bold text-navy">Alerts</h3>
          {alerts?.length ? (
            <>
              <ul className={`mt-3 divide-y divide-white/10 ${showAll ? "max-h-96 overflow-y-auto" : ""}`}>
                {(showAll ? alerts : alerts.slice(0, FIRST_SHOWN)).map((a) => (
                  <li key={a.id} className="py-3 first:pt-0">
                    <p className="text-xs tabular-nums text-muted">{when(a.time, now.today)}</p>
                    <p className="mt-0.5 font-semibold text-navy">{a.title}</p>
                    <p className="mt-0.5 break-words text-sm leading-6 text-ink">{a.text}</p>
                  </li>
                ))}
              </ul>
              {alerts.length > FIRST_SHOWN && (
                <button
                  type="button"
                  onClick={() => setShowAll((all) => !all)}
                  className="text-sm font-semibold text-lilac underline-offset-4 hover:underline"
                >
                  {showAll ? "Show fewer" : `Show all ${alerts.length}`}
                </button>
              )}
            </>
          ) : (
            <p className="mt-3 text-sm leading-6 text-ink">
              No alerts yet. The first one appears when rain starts, or when the AI expects flooding in a village.
            </p>
          )}
          <AlertSwitch area={area} setArea={setArea} />
          {now?.phones_connected && <p className="mt-2 text-sm text-muted">The team's Telegram channel is connected too.</p>}
        </div>
      </div>

      <div role="alert" className="fixed inset-x-4 bottom-4 z-50 sm:left-auto sm:w-96">
        {fresh.length > 0 && (
          <div className="rounded-2xl border border-white/20 bg-storm-2 p-5 shadow-2xl">
            <ul className="max-h-[50vh] space-y-3 overflow-y-auto">
              {fresh.map((a) => (
                <li key={a.id}>
                  <p className="font-semibold text-navy">{a.title}</p>
                  <p className="mt-1 break-words text-sm leading-6 text-ink">{a.text}</p>
                </li>
              ))}
            </ul>
            <div className="mt-4 flex gap-2">
              <a href="#forecast" onClick={() => setFresh([])} className="pill-button inline-flex min-h-11 items-center px-5 text-sm">
                See the forecast
              </a>
              <button type="button" onClick={() => setFresh([])} className="ghost-button min-h-11 px-5 text-sm">
                Close
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
