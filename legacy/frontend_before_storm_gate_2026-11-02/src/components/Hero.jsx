import { useEffect, useState } from "react";

/**
 * Hero: headline, subtext, two buttons, and the glass "Risk Panel" card
 * carrying the Location selector (scenario is auto-generated from
 * Open-Meteo rainfall) plus the Sample Data tag.
 */
export default function Hero({
  config,
  location,
  setLocation,
  scenario,
  dashboard,
}) {
  const [heroPhoto, setHeroPhoto] = useState(false);

  // Optional user-supplied photo at assets/hero.jpg (never required).
  useEffect(() => {
    fetch("assets/hero.jpg", { method: "HEAD" })
      .then((response) => {
        if (response.ok) setHeroPhoto(true);
      })
      .catch(() => setHeroPhoto(false));
  }, []);

  const risk = dashboard?.risk_index;
  const water = dashboard?.water_level;
  const locations = config?.locations || [];

  const barColor = risk
    ? {
        Low: "bg-risk-low",
        Medium: "bg-risk-medium",
        High: "bg-risk-high",
        Critical: "bg-risk-critical",
      }[risk.class]
    : "bg-teal";

  return (
    <section
      id="home"
      className={`hero-surface relative overflow-hidden ${heroPhoto ? "hero-photo" : ""}`}
      style={heroPhoto ? { ["--hero-photo"]: "url(assets/hero.jpg)" } : undefined}
    >
      <div className="hero-overlay" aria-hidden="true" />

      <div className="relative mx-auto grid max-w-[1400px] gap-10 px-4 pb-40 pt-14 sm:px-6 md:grid-cols-2 md:pb-44 md:pt-24">
        {/* Left column: copy + buttons */}
        <div className="rounded-2xl bg-navy/90 p-6 text-white shadow-glass backdrop-blur-md sm:p-8">
          <h1 className="animate-fade-up text-5xl font-bold leading-[1.1] tracking-tight sm:text-6xl">
            Stay Ahead of the Flood.
          </h1>
          <p className="animate-fade-up delay-100 mt-5 max-w-xl text-base leading-7 text-white/85 sm:text-lg">
            Research insights and scenario-based hazard information to help
            communities stay informed, prepared, and safe.
          </p>

          <div className="animate-fade-up delay-200 mt-8 flex flex-wrap gap-4">
            <a
              href="#hazard-map"
              className="pill-button px-6 py-3 text-sm shadow-lg sm:text-base"
            >
              Explore Hazard Map
            </a>
            <a
              href="#safety"
              className="rounded-full border border-white/70 px-6 py-3 text-sm font-semibold text-white transition hover:bg-white/15 sm:text-base"
            >
              Discover Safety Tips
            </a>
          </div>

          <p className="mt-6 max-w-xl text-xs leading-5 text-white/70">
            {config?.risk_index_note}
          </p>
        </div>

        {/* Right column: Floating risk panel matching reference image */}
        <div className="glass-card self-start p-6 text-white sm:p-8">
          <div className="flex items-start justify-between gap-3">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-white/80">
              Risk Panel
            </h2>
            <span className="rounded-md border border-white/60 bg-white/85 px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wide text-navy">
              Sample Data
            </span>
          </div>

          {/* Single global selector: scenario is auto-generated from
              Open-Meteo rainfall whenever Location changes. */}
          <div className="mt-6 grid gap-4">
            <label className="block text-xs font-medium text-white/80">
              Location
              <select
                value={location}
                onChange={(event) => setLocation(event.target.value)}
                className="mt-1.5 w-full rounded-xl border border-white/40 bg-white/20 px-3 py-2 text-sm font-semibold text-white backdrop-blur-sm [&>option]:text-ink"
              >
                {locations.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {/* Readout Section: Matches reference image layout */}
          <dl className="mt-8 space-y-4 text-sm">
            <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-3">
              <dt className="text-white/75">Location</dt>
              <dd className="font-semibold">{dashboard?.location || "—"}</dd>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between gap-3">
                <dt className="text-white/75">Risk Level</dt>
                <dd className="font-semibold">
                  {risk ? `${risk.class} (${risk.score.toFixed(2)})` : "—"}
                </dd>
              </div>
              <div
                className="h-2 w-full overflow-hidden rounded-full bg-white/25"
                role="img"
                aria-label={
                  risk
                    ? `Risk index ${risk.score.toFixed(2)} of 1.00, class ${risk.class}`
                    : "Risk index unavailable"
                }
              >
                <div
                  className={`h-full rounded-full ${barColor} transition-all duration-500`}
                  style={{ width: risk ? `${Math.round(risk.score * 100)}%` : "0%" }}
                />
              </div>
            </div>

            <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-3">
              <dt className="text-white/75">Water Level</dt>
              <dd className="font-semibold">
                {water
                  ? `${water.value_m.toFixed(1)} m (${water.marker})`
                  : "—"}
              </dd>
            </div>

            <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-3">
              <dt className="text-white/75">Risk Panel</dt>
              <dd className="font-semibold">{dashboard?.scenario || scenario}</dd>
            </div>
          </dl>

          <p className="mt-6 border-t border-white/25 pt-3 text-[11px] leading-4 text-white/70 italic">
            {water?.note}
          </p>
        </div>
      </div>
    </section>
  );
}