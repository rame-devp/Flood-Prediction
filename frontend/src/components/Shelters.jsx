/**
 * Safe Shelter Finder.
 *
 * Ships ONLY placeholder entries. Buttons stay disabled with a tooltip,
 * no addresses or phone numbers are shown, and one real data point per
 * district (mean distance to the nearest OpenStreetMap hospital) is displayed alongside.
 */
export default function Shelters({ dashboard, loading }) {
  const sheltersData = dashboard?.shelters;
  const shelters = sheltersData?.shelters || [];
  const districtSummary = dashboard?.district_summary || {};

  return (
    <section id="shelters" className="mx-auto mt-16 max-w-[1200px] px-4 sm:px-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-2xl font-bold text-navy">Safe Shelter Finder</h2>
        <p className="text-sm text-muted">
          Distances measured from {dashboard?.location || "the selected town"}
        </p>
      </div>

      <div
        className="mt-3 rounded-xl border border-warn/30 bg-warn-soft px-4 py-3 text-sm text-warn"
        role="note"
      >
        <strong>Placeholder shelters.</strong> Replace with Disaster Management
        Centre verified shelters. Distances are computed from the selected town
        to placeholder coordinates - they do not point at real evacuation
        centres.
      </div>

      {loading ? (
        <p className="mt-6 text-sm text-muted" role="status">
          Loading shelters…
        </p>
      ) : (
        <div className="mt-5 grid gap-4 md:grid-cols-3">
          {shelters.map((shelter) => (
            <article key={shelter.id} className="card p-5">
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-base font-semibold leading-6 text-navy">
                  {shelter.name}
                </h3>
                <span className="shrink-0 rounded-full border border-warn/50 bg-warn-soft px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wide text-warn">
                  {shelter.badge}
                </span>
              </div>

              <p className="mt-2 text-sm text-muted">{shelter.district} District</p>

              <p className="mt-3 text-2xl font-bold text-navy">
                {shelter.distance_km.toFixed(1)}{" "}
                <span className="text-sm font-semibold text-muted">km</span>
              </p>
              <p className="text-[11px] text-muted">
                from {shelter.distance_from_town}
              </p>
              {shelter.distance_note && (
                <p className="mt-1 text-[11px] leading-4 text-warn">
                  {shelter.distance_note}
                </p>
              )}

              <p className="mt-3 rounded-lg bg-panel px-3 py-2 text-[11px] leading-4 text-ink">
                {shelter.replacement_note}
              </p>

              <div className="mt-4 flex flex-col gap-2">
                <button
                  type="button"
                  disabled={!shelter.get_directions_enabled}
                  title={shelter.disabled_tooltip}
                  className="cursor-not-allowed rounded-full bg-panel px-4 py-2.5 text-sm font-semibold text-muted opacity-70"
                  aria-disabled="true"
                >
                  Get Directions
                </button>
                <button
                  type="button"
                  disabled={!shelter.view_alternative_enabled}
                  title={shelter.disabled_tooltip}
                  className="cursor-not-allowed rounded-full border border-map-border px-4 py-2.5 text-sm font-semibold text-muted opacity-70"
                  aria-disabled="true"
                >
                  View Alternative Shelters
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {/* One real data point per district */}
      <div className="mt-6 rounded-2xl bg-panel p-5">
        <h3 className="text-sm font-semibold text-navy">
          Average distance to the nearest hospital, by district
        </h3>
        <p className="mt-1 text-[11px] text-muted">
          Real statistic: each GN division's median distance to the nearest
          OpenStreetMap hospital, averaged over the district by area.
        </p>
        <dl className="mt-3 grid gap-3 sm:grid-cols-3">
          {Object.entries(districtSummary).map(([district, values]) => (
            <div key={district} className="rounded-xl border border-white/10 bg-white/5 p-3">
              <dt className="text-xs font-medium text-muted">{district}</dt>
              <dd className="mt-1 text-xl font-bold text-navy">
                {values.nearest_hospital_km_mean.toFixed(2)}{" "}
                <span className="text-xs font-semibold text-muted">km</span>
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
