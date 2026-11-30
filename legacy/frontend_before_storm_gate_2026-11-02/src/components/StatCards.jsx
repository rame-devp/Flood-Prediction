import Sparkline from "./Sparkline.jsx";

function Card({ title, icon, children, loading }) {
  return (
    <article className="card flex flex-col p-5 transition-all duration-300 hover:shadow-lg hover:-translate-y-1">
      <header className="flex items-center gap-2.5">
        <span
          className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-panel text-navy"
          aria-hidden="true"
        >
          {icon}
        </span>
        <h3 className="text-sm font-semibold text-navy">{title}</h3>
      </header>
      <div className="mt-3 flex-1">
        {loading ? (
          <p className="text-sm text-muted" role="status">
            Loading…
          </p>
        ) : (
          children
        )}
      </div>
    </article>
  );
}

const ICONS = {
  risk: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
      <path
        d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z"
        stroke="currentColor"
        strokeWidth="1.8"
      />
      <path d="M8.5 12l2.5 2.5 4.5-5" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  ),
  water: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
      <path
        d="M3 16c2 0 2-1.6 4-1.6S9 16 11 16s2-1.6 4-1.6S17 16 19 16M3 20c2 0 2-1.6 4-1.6S9 20 11 20s2-1.6 4-1.6S17 20 19 20"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <path d="M12 3c2.6 3.2 4.5 5.6 4.5 7.7A4.5 4.5 0 0112 15a4.5 4.5 0 01-4.5-4.3C7.5 8.6 9.4 6.2 12 3z" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  ),
  rain: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
      <path
        d="M7 15a4 4 0 01-.4-8A5.5 5.5 0 0117.5 8 3.5 3.5 0 0117 15H7z"
        stroke="currentColor"
        strokeWidth="1.8"
      />
      <path d="M9 18l-1 2.5M13 18l-1 2.5M17 18l-1 2.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  ),
  alert: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
      <path
        d="M6 9a6 6 0 1112 0c0 5 2 6 2 6H4s2-1 2-6z"
        stroke="currentColor"
        strokeWidth="1.8"
      />
      <path d="M10 19a2 2 0 004 0" stroke="currentColor" strokeWidth="1.8" />
    </svg>
  ),
};

/**
 * Four stat cards overlapping the bottom of the hero.
 * Each carries a sparkline of its value across the five scenarios.
 */
export default function StatCards({ dashboard, loading }) {
  const risk = dashboard?.risk_index;
  const water = dashboard?.water_level;
  const rain = dashboard?.rainfall;
  const alerts = dashboard?.alerts;
  const spark = dashboard?.sparklines;

  return (
    <section
      aria-label="Scenario statistics"
      className="relative z-10 mx-auto max-w-[1200px] px-4 sm:px-6"
    >
      <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
        {/* 1. Flood Risk Level */}
        <Card title="Flood Risk Level" icon={ICONS.risk} loading={loading}>
          {risk && (
            <>
              <div className="flex items-end justify-between gap-2">
                <span
                  className={`text-3xl font-bold ${
                    {
                      Low: "text-good",
                      Medium: "text-[#2b6cb0]",
                      High: "text-[#b7791f]",
                      Critical: "text-alert-urgent-ink",
                    }[risk.class] || "text-navy"
                  }`}
                >
                  {risk.class}
                </span>
                <span className="text-xs font-semibold text-muted">
                  index {risk.score.toFixed(2)}
                </span>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-muted">
                {risk.trend_vs_normal === "Same"
                  ? "Stable relative to Normal"
                  : `${risk.trend_vs_normal} vs Normal`}{" "}
                ({risk.normal_score.toFixed(2)})
              </p>
              <div className="mt-4">
                <Sparkline
                  values={spark?.risk_index || []}
                  labels={spark?.labels || []}
                  ariaLabel={`Flood risk index across scenarios: ${(spark?.risk_index || []).join(", ")}`}
                />
              </div>
            </>
          )}
        </Card>

        {/* 2. River Water Level */}
        <Card title="River Water Level" icon={ICONS.water} loading={loading}>
          {water && (
            <>
              <div className="flex items-end justify-between gap-2">
                <span className="text-3xl font-bold text-navy">
                  {water.value_m.toFixed(1)}m
                </span>
                <span className="text-xs font-semibold text-muted">
                  max {water.scenario_max_m.toFixed(1)}m
                </span>
              </div>
              <p className="mt-2 text-xs">
                <span
                  className={`font-semibold ${
                    water.marker === "Rising" ? "text-alert-urgent-ink" : "text-good"
                  }`}
                >
                  {water.marker}
                </span>{" "}
                <span className="text-muted">versus Normal</span>
              </p>
              <div className="mt-4">
                <Sparkline
                  values={spark?.water_level || []}
                  labels={spark?.labels || []}
                  ariaLabel={`Water level across scenarios in metres: ${(spark?.water_level || []).join(", ")}`}
                />
              </div>
            </>
          )}
        </Card>

        {/* 3. Rainfall Intensity */}
        <Card title="Rainfall Intensity" icon={ICONS.rain} loading={loading}>
          {rain && (
            <>
              <div className="flex items-end justify-between gap-2">
                <span className="text-3xl font-bold text-navy">
                  {rain.value_mm_7d.toFixed(1)}
                </span>
                <span className="text-xs font-semibold text-muted">mm / 7d</span>
              </div>
              <p className="mt-2 text-xs text-muted">
                Percentile {rain.percentile_key}
                {rain.multiplier !== 1 ? ` x ${rain.multiplier}` : ""}
              </p>
              <div className="mt-4">
                <Sparkline
                  values={spark?.rainfall || []}
                  labels={spark?.labels || []}
                  ariaLabel={`Rainfall per 7 days across scenarios in millimetres: ${(spark?.rainfall || []).join(", ")}`}
                />
              </div>
            </>
          )}
        </Card>

        {/* 4. Active Alerts */}
        <Card title="Active Alerts" icon={ICONS.alert} loading={loading}>
          {alerts && (
            <>
              <div className="flex items-end justify-between gap-2">
                <span className="text-3xl font-bold text-navy">
                  {alerts.total}
                </span>
                <span className="text-xs font-semibold text-alert-urgent-ink">
                  {alerts.most_severe_count} {alerts.most_severe_level}
                </span>
              </div>
              <p className="mt-2 text-xs text-muted">
                Across the six monitored towns
              </p>
              <div className="mt-4">
                <Sparkline
                  values={spark?.alerts || []}
                  labels={spark?.labels || []}
                  ariaLabel={`Alert count across scenarios: ${(spark?.alerts || []).join(", ")}`}
                />
              </div>
            </>
          )}
        </Card>
      </div>

      <p className="mt-4 text-center text-[11px] text-muted italic">
        {dashboard?.disclaimer}
      </p>
    </section>
  );
}
