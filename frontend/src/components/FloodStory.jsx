import { useEffect, useMemo, useRef, useState } from "react";
import api from "../api.js";

/**
 * "From the clouds to the river": the January 2024 Batticaloa floods told
 * with real data. Rain hangs from the top like a hyetograph; river flow and
 * the Bi-LSTM forecasts rise from the bottom. Everything draws itself when
 * the chart scrolls into view.
 */
const W = 1100;
const H = 420;
const PAD = { left: 56, right: 56, top: 24, bottom: 40 };
const SPLIT = 0.42; // share of height for the rain panel

function fmtDay(date) {
  const d = new Date(`${date}T00:00:00`);
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

function useInView(threshold = 0.25) {
  const ref = useRef(null);
  const [inView, setInView] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node || inView) return undefined;
    if (!("IntersectionObserver" in window)) {
      setInView(true);
      return undefined;
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setInView(true);
          observer.disconnect();
        }
      },
      { threshold }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [inView, threshold]);
  return [ref, inView];
}

function CountUp({ value, decimals = 0, active }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    if (!active) return undefined;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setShown(value);
      return undefined;
    }
    let frame = 0;
    const start = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - start) / 1600);
      setShown(value * (1 - Math.pow(1 - t, 3)));
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [value, active]);
  return <>{shown.toFixed(decimals)}</>;
}

function Chart({ days }) {
  const innerW = W - PAD.left - PAD.right;
  const rainH = (H - PAD.top - PAD.bottom) * SPLIT;
  const flowTop = PAD.top + rainH + 18;
  const flowH = H - PAD.bottom - flowTop;
  const step = innerW / days.length;
  const maxRain = Math.max(...days.map((d) => d.rain_mm), 1);
  const maxFlow = Math.max(...days.flatMap((d) => [d.flow_m3s || 0, d.flow_forecast_1d || 0, d.flow_forecast_3d || 0]), 1) * 1.08;
  const x = (i) => PAD.left + step * i + step / 2;
  const yFlow = (v) => flowTop + flowH - (v / maxFlow) * flowH;

  const line = (key, shift = 0) =>
    days
      .map((d, i) =>
        d[key] == null || i + shift >= days.length ? null : `${x(i + shift).toFixed(1)},${yFlow(d[key]).toFixed(1)}`
      )
      .filter(Boolean)
      .map((pt, i) => `${i ? "L" : "M"}${pt}`)
      .join(" ");
  const area = `${line("flow_m3s")} L${x(days.length - 1)},${flowTop + flowH} L${x(0)},${flowTop + flowH} Z`;
  const ticks = days.filter((_, i) => i % 7 === 0);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img"
      aria-label="Daily rainfall and river flow in Batticaloa, January to February 2024, with Bi-LSTM forecasts">
      <defs>
        <linearGradient id="flowFill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="#8fb4d9" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#8fb4d9" stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* Rain panel (bars hang from the top) */}
      <text x={PAD.left - 10} y={PAD.top + 10} textAnchor="end" fontSize="11" fill="#9a9cad">mm</text>
      <line x1={PAD.left} x2={W - PAD.right} y1={PAD.top} y2={PAD.top} stroke="rgba(255,255,255,.12)" />
      {days.map((d, i) => {
        const h = (d.rain_mm / maxRain) * rainH;
        return h > 0.5 ? (
          <rect key={d.date} className="rain-bar" x={x(i) - step * 0.32} y={PAD.top} width={step * 0.64} height={h}
            rx="2" fill={d.rain_mm >= 50 ? "#c9a7e8" : "#6d7e95"} style={{ animationDelay: `${i * 18}ms` }}>
            <title>{`${fmtDay(d.date)}: ${d.rain_mm} mm`}</title>
          </rect>
        ) : null;
      })}
      {days.map((d, i) => d.rain_mm >= 90 && (
        <text key={`l${d.date}`} x={x(i) + step * 0.55} y={PAD.top + (d.rain_mm / maxRain) * rainH - 2} textAnchor="start" fontSize="12" fill="#e4d2fb">
          {Math.round(d.rain_mm)} mm
        </text>
      ))}

      {/* Flow panel */}
      {[0.5, 1].map((f) => (
        <g key={f}>
          <line x1={PAD.left} x2={W - PAD.right} y1={yFlow(maxFlow * f / 1.08)} y2={yFlow(maxFlow * f / 1.08)} stroke="rgba(255,255,255,.06)" />
          <text x={PAD.left - 10} y={yFlow(maxFlow * f / 1.08) + 4} textAnchor="end" fontSize="11" fill="#9a9cad">
            {Math.round(maxFlow * f / 1.08)}
          </text>
        </g>
      ))}
      <text x={PAD.left - 10} y={flowTop + flowH + 4} textAnchor="end" fontSize="11" fill="#9a9cad">0</text>
      <line x1={PAD.left} x2={W - PAD.right} y1={flowTop + flowH} y2={flowTop + flowH} stroke="rgba(255,255,255,.18)" />
      <path d={area} fill="url(#flowFill)" className="rain-bar" style={{ transformOrigin: "bottom", animationDelay: "0.4s" }} />
      <path d={line("flow_m3s")} className="draw-line" style={{ "--len": 3000 }} fill="none" stroke="#e9edf5" strokeWidth="2.5" />
      <path d={line("flow_forecast_1d")} className="draw-line late" style={{ "--len": 3000 }} fill="none" stroke="#c9a7e8" strokeWidth="2" strokeDasharray="0" />
      <path d={line("flow_forecast_3d", 2)} className="draw-line late" style={{ "--len": 3000 }} fill="none" stroke="#c9a7e8" strokeOpacity="0.55" strokeWidth="1.6" />

      {ticks.map((d) => {
        const i = days.indexOf(d);
        return (
          <text key={`t${d.date}`} x={x(i)} y={H - 12} textAnchor="middle" fontSize="11" fill="#9a9cad">{fmtDay(d.date)}</text>
        );
      })}
      <text x={W - PAD.right + 10} y={flowTop + 8} fontSize="11" fill="#9a9cad">m³/s</text>
    </svg>
  );
}

export default function FloodStory() {
  const [story, setStory] = useState(null);
  const [summary, setSummary] = useState(null);
  const [error, setError] = useState(null);
  const [chartRef, chartInView] = useInView(0.2);
  const [statsRef, statsInView] = useInView(0.3);

  useEffect(() => {
    api.floodStory().then(setStory).catch((e) => setError(e.message));
    api.researchSummary().then(setSummary).catch(() => setSummary(null));
  }, []);

  // the section grows when its data arrives, so a link to #story has to land again
  useEffect(() => {
    if (story && window.location.hash === "#story") document.getElementById("story").scrollIntoView({ behavior: "instant" });
  }, [story]);

  const flowNse = useMemo(() => story?.nse_by_lead_day?.["discharge_m3s|Bi-LSTM"] || [], [story]);
  const persistNse = story?.nse_by_lead_day?.["discharge_m3s|Persistence baseline"] || [];
  const rainNse = story?.nse_by_lead_day?.["rainfall_mm|Bi-LSTM"] || [];
  const climNse = story?.nse_by_lead_day?.["rainfall_mm|Climatology baseline"] || [];

  if (error) {
    return (
      <section id="story" className="mt-16">
        <p className="text-sm text-muted">The flood story needs the forecast results: {error}</p>
      </section>
    );
  }

  return (
    <section id="story" className="mt-20">
      <h2 className="font-display max-w-4xl text-balance text-[2.2rem] leading-[1.05] text-navy sm:text-[3rem]">
        Batticaloa, January 2024. Three days of rain, one river rising.
      </h2>
      <p className="mt-6 max-w-2xl text-base leading-7 text-ink/80">
        This is real data from our test period, which the models never saw
        while training. Rain is satellite-and-station CHIRPS; river flow is the
        GloFAS reanalysis. Watch the river answer the rain, and see how closely
        the Bi-LSTM forecast followed it.
      </p>

      {/* Headline numbers */}
      <div ref={statsRef} className="mt-14 grid gap-px overflow-hidden rounded-3xl border border-white/10 bg-white/10 sm:grid-cols-3">
        {[
          { value: story?.three_day_rain_mm, decimals: 1, unit: "mm", label: "of rain in three days, 8–10 January" },
          { value: story?.wettest_day?.rain_mm, decimals: 0, unit: "mm", label: `on ${story ? fmtDay(story.wettest_day.date) : "the wettest day"} alone` },
          {
            value: story?.peak_flow_day?.flow_m3s, decimals: 1, unit: "m³/s",
            label: story ? `river peak on ${fmtDay(story.peak_flow_day.date)}. Bi-LSTM forecast a day ahead: ${story.peak_flow_day.flow_forecast_1d} m³/s` : "river peak",
          },
        ].map((stat) => (
          <div key={stat.unit + stat.label} className="bg-storm-2/95 p-7 sm:p-8">
            <p className="font-display text-5xl text-white sm:text-6xl">
              {stat.value != null ? <CountUp value={stat.value} decimals={stat.decimals} active={statsInView} /> : "—"}
              <span className="ml-2 font-sans text-base text-lilac">{stat.unit}</span>
            </p>
            <p className="mt-3 text-sm leading-6 text-muted">{stat.label}</p>
          </div>
        ))}
      </div>

      {/* Chart */}
      <div ref={chartRef} className={`card mt-8 p-4 sm:p-8 ${chartInView ? "in-view" : ""}`}>
        <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-muted">
          <span className="flex items-center gap-2"><i className="inline-block h-3 w-2 rounded-sm bg-[#6d7e95]" />Daily rain (CHIRPS)</span>
          <span className="flex items-center gap-2"><i className="inline-block h-3 w-2 rounded-sm bg-lilac" />50 mm or more</span>
          <span className="flex items-center gap-2"><i className="inline-block h-0.5 w-5 bg-[#e9edf5]" />River flow (GloFAS)</span>
          <span className="flex items-center gap-2"><i className="inline-block h-0.5 w-5 bg-lilac" />Bi-LSTM, 1 day ahead</span>
          <span className="flex items-center gap-2"><i className="inline-block h-0.5 w-5 bg-lilac/50" />Bi-LSTM, 3 days ahead</span>
        </div>
        {story ? <Chart days={story.days} /> : <div className="h-[320px] animate-pulse rounded-2xl bg-white/5" />}
        <p className="mt-4 text-xs leading-5 text-muted">
          Batticaloa Town, 1 January – 29 February 2024. River flow is modelled
          from real weather (no gauge records were available).
        </p>
      </div>

      {/* What the models learned */}
      <div className="mt-8 grid gap-6 lg:grid-cols-3">
        <article className="card p-7">
          <h3 className="text-lg font-bold text-navy">River forecast skill</h3>
          <p className="mt-4 text-sm leading-6 text-ink/85">
            Nash–Sutcliffe efficiency on 2024–2026 test data (1 is perfect).
          </p>
          <div className="mt-5 space-y-3">
            {flowNse.map((v, i) => (
              <div key={i}>
                <div className="flex justify-between text-xs text-muted">
                  <span>{i + 1} day{i ? "s" : ""} ahead</span>
                  <span><b className="text-white">{v.toFixed(2)}</b> vs {persistNse[i]?.toFixed(2)} baseline</span>
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-white/10">
                  <div className="h-full rounded-full bg-lilac transition-all duration-1000" style={{ width: chartInView ? `${Math.max(0, v) * 100}%` : "0%" }} />
                </div>
              </div>
            ))}
          </div>
          {summary?.unseen_town_flow_nse_day1 && (
            <p className="mt-5 text-xs leading-5 text-muted">
              On a town left out of training: {summary.unseen_town_flow_nse_day1.min}–{summary.unseen_town_flow_nse_day1.max} one day ahead.
            </p>
          )}
        </article>

        <article className="card p-7">
          <h3 className="text-lg font-bold text-navy">Severity models</h3>
          <p className="mt-4 text-sm leading-6 text-ink/85">Macro-F1 on Low / Medium / High, learned from real satellite-observed floods (Copernicus GFM 2015–2026), tested on areas the model never saw.</p>
          <ul className="mt-5 space-y-2.5">
            {(summary?.severity_models || []).map((m) => (
              <li key={m.model} className="flex items-center gap-3 text-xs">
                <span className="w-32 shrink-0 text-muted">{m.model}</span>
                <span className="h-1.5 flex-1 rounded-full bg-white/10">
                  <span className={`block h-full rounded-full ${m.model === summary.best_severity_model ? "bg-lilac" : "bg-white/40"}`}
                    style={{ width: `${m.f1_macro * 100}%` }} />
                </span>
                <span className="w-10 text-right text-white">{m.f1_macro.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </article>

        <article className="card p-7">
          <h3 className="text-lg font-bold text-navy">What it can't do yet</h3>
          <p className="mt-4 text-sm leading-6 text-ink/85">
            Rain from rain history alone is hard: day-ahead NSE{" "}
            <b className="text-white">{rainNse[0]?.toFixed(2) ?? "—"}</b>, close to the seasonal
            average ({climNse[0]?.toFixed(2) ?? "—"}). Severity means how often a place
            floods, not how deep: satellites pass every 5–12 days, so short floods can be missed.
          </p>
          <p className="mt-4 text-sm leading-6 text-ink/85">
            Next: damage records from the Disaster Management Centre and
            gauge levels from the Irrigation Department.
          </p>
        </article>
      </div>
    </section>
  );
}
