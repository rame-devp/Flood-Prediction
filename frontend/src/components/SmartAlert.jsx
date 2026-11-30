const STYLES = {
  Urgent: {
    border: "border-alert-urgent",
    chip: "bg-alert-urgent/20 text-alert-urgent-ink",
    icon:
      "M12 3.5L21 19H3L12 3.5zM12 10v4M12 16.5v.5",
  },
  Advisory: {
    border: "border-alert-advisory",
    chip: "bg-lilac/15 text-lilac-bright",
    icon: "M12 3a9 9 0 100 18 9 9 0 000-18zM12 8v5M12 16v.5",
  },
  Info: {
    border: "border-alert-info",
    chip: "bg-sky/15 text-sky",
    icon: "M12 3a9 9 0 100 18 9 9 0 000-18zM12 11v5M12 8v.5",
  },
};

function SeverityIcon({ label }) {
  const style = STYLES[label] || STYLES.Info;
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <path
        d={style.icon}
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Smart Alert: three cards for the three highest-index towns in the
 * selected scenario. Colour is always paired with an icon and a text
 * label, and every card states it is a demo alert.
 */
export default function SmartAlert({ dashboard, loading }) {
  const alerts = dashboard?.alerts?.cards || [];

  return (
    <section id="alerts" className="mx-auto mt-16 max-w-[1200px] px-4 sm:px-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-2xl font-bold text-navy">Smart Alert</h2>
        <p className="text-sm text-muted">
          Scenario: {dashboard?.scenario || "—"} · demo alerts across six towns
        </p>
      </div>

      <p className="mt-1 text-sm text-muted">
        {dashboard?.alerts?.note}
      </p>

      {loading ? (
        <p className="mt-6 text-sm text-muted" role="status">
          Loading alerts…
        </p>
      ) : (
        <div className="mt-5 grid gap-4 md:grid-cols-3">
          {alerts.map((alert) => {
            const style = STYLES[alert.severity_label] || STYLES.Info;
            return (
              <article
                key={alert.location}
                className={`card border-l-4 ${style.border} p-5`}
              >
                <div className="flex items-center justify-between gap-3">
                  {/* Colour + icon + text label together */}
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold uppercase tracking-wide ${style.chip}`}
                  >
                    <SeverityIcon label={alert.severity_label} />
                    {alert.severity_label}
                  </span>
                  <span className="text-[11px] font-medium text-muted">
                    Risk class: {alert.risk_class}
                  </span>
                </div>

                <h3 className="mt-3 text-lg font-semibold text-navy">
                  {alert.location}
                </h3>
                <p className="text-sm text-muted">{alert.district} District</p>

                <dl className="mt-3 space-y-1.5 text-sm">
                  <div className="flex justify-between gap-2">
                    <dt className="text-muted">Risk index</dt>
                    <dd className="font-semibold text-ink">
                      {alert.index.toFixed(2)}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-muted">Timestamp</dt>
                    <dd className="text-right font-medium text-ink">
                      {alert.timestamp}
                    </dd>
                  </div>
                </dl>

                <div className="mt-3 rounded-xl bg-panel p-3">
                  <p className="text-xs font-semibold uppercase tracking-wide text-navy">
                    Recommended Action
                  </p>
                  <p className="mt-1 text-sm leading-6 text-ink">
                    {alert.recommended_action}
                  </p>
                </div>

                <p className="mt-3 text-[11px] font-medium text-alert-urgent-ink">
                  {alert.disclaimer}
                </p>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
