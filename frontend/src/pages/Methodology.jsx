import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";
import Footer from "../components/Footer.jsx";
import RiskMatrix from "../components/RiskMatrix.jsx";

const CLASS_COLORS = { Low: "#7fd1b0", Medium: "#e8c66a", High: "#f0975a" };
const fmt = (v, digits = 3) => (v === null || v === undefined ? "—" : Number(v).toFixed(digits));

/* ------------------------------------------------------------------
   Small chart helpers (SVG/HTML only - no chart library, no hotlinked imgs)
   ------------------------------------------------------------------ */
function ConfusionMatrix({ matrix, labels }) {
  return (
    <figure>
      <div className="overflow-x-auto">
        <table className="w-full text-center text-sm" aria-label="Confusion matrix, rows actual, columns predicted">
          <thead>
            <tr className="text-xs text-muted">
              <th scope="col" className="py-2 text-left">Actual ↓ / Predicted →</th>
              {labels.map((label) => (
                <th key={label} scope="col" className="py-2">{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={labels[i]} className="border-t border-panel">
                <th scope="row" className="py-2 text-left text-xs font-medium text-ink">{labels[i]}</th>
                {row.map((value, j) => (
                  <td
                    key={labels[j]}
                    className={`py-2 font-semibold ${i === j ? "text-navy" : "text-muted"}`}
                    style={i === j ? { background: `${CLASS_COLORS[labels[i]]}33` } : undefined}
                  >
                    {value.toLocaleString()}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="mt-2 text-[11px] text-muted">
        Held-out spatial test set: 10 km blocks the model never saw in training.
      </figcaption>
    </figure>
  );
}

function BarChart({ data, caption, unit = "", digits = 0 }) {
  const max = Math.max(...data.map((d) => d.value)) || 1;
  return (
    <figure>
      <ul className="space-y-2" role="img"
        aria-label={`${caption}: ${data.map((d) => `${d.label} ${d.value}${unit}`).join(", ")}`}>
        {data.map((item) => (
          <li key={item.label} className="flex items-center gap-3 text-xs">
            <span className="w-40 shrink-0 break-words text-right text-ink">{item.label}</span>
            <span className="h-4 flex-1 overflow-hidden rounded-full bg-panel">
              <span
                className="block h-full rounded-full"
                style={{ width: `${(item.value / max) * 100}%`, background: item.color || "#c9a7e8" }}
              />
            </span>
            <span className="w-20 shrink-0 font-semibold text-navy">
              {item.value.toLocaleString(undefined, { maximumFractionDigits: digits })}
            </span>
          </li>
        ))}
      </ul>
      <figcaption className="mt-2 text-[11px] text-muted">{caption}</figcaption>
    </figure>
  );
}

const MODEL_COLUMNS = [
  ["f1_macro", "Macro-F1"],
  ["accuracy", "Accuracy"],
  ["kappa", "Kappa"],
  ["auc_ovr_macro", "AUC (OvR)"],
  ["csi_flood", "CSI (flood)"],
  ["brier_multiclass", "Brier"],
];

const IMAGE_DESCRIPTIONS = {
  "shap_importance.png": "SHAP importance of each real factor for the LightGBM severity model.",
};

export default function Methodology({ config }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api
      .methodology()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  if (error) {
    return (
      <>
        <main className="mx-auto max-w-3xl px-6 py-16">
          <p role="alert" className="text-alert-urgent-ink">{error}</p>
          <Link to="/" className="text-navy underline">Back home</Link>
        </main>
        <Footer config={config} />
      </>
    );
  }

  if (!data) {
    return (
      <>
        <main className="mx-auto max-w-3xl px-6 py-16">
          <p role="status" className="text-muted">Loading methodology…</p>
        </main>
        <Footer config={config} />
      </>
    );
  }

  const metrics = data.metrics;
  const best = metrics.best_model_results;
  const lodo = metrics.leave_one_district_out;
  const dataset = data.dataset;

  return (
    <>
      <main className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6">
        <p className="text-sm text-muted">
          <Link to="/" className="text-navy underline hover:text-teal">Home</Link> / Methodology
        </p>
        <h1 className="mt-3 text-3xl font-bold text-navy">Methodology</h1>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink">
          Everything on this page is read from the real-data pipeline and the
          models trained on it. No synthetic rows are used, and nothing is
          estimated by hand.
        </p>

        {/* ---------------- Dataset ---------------- */}
        <section id="dataset" className="mt-8 card p-6">
          <h2 className="text-xl font-bold text-navy">The real dataset</h2>
          <p className="mt-1 text-sm text-muted">
            One row is one 100 m × 100 m place in Ampara, Batticaloa or Trincomalee.
            Places in permanent water, or seen by fewer than {dataset.min_observations} radar
            passes, are left out.
          </p>
          <div className="mt-4 grid gap-3 sm:grid-cols-4">
            {[
              ["Places (100 m)", dataset.cells],
              ["GN divisions", dataset.gn_divisions],
              ["Training rows", dataset.training_rows],
              ["Factors", dataset.factors.length],
            ].map(([label, value]) => (
              <div key={label} className="rounded-xl bg-panel p-3">
                <p className="text-xs text-muted">{label}</p>
                <p className="text-2xl font-bold text-navy">{value.toLocaleString()}</p>
              </div>
            ))}
          </div>
          <p className="mt-4 rounded-lg bg-panel px-3 py-2 text-xs leading-5 text-ink">
            <strong>Severity label:</strong> Low = never seen flooded; Medium = flooded on 1 to{" "}
            {metrics.medium_high_cutoff_flood_days} satellite dates; High = flooded on more dates
            (the cut-off is the median for flooded places). Source: Copernicus Global Flood
            Monitoring, every Sentinel-1 pass 2015–2026.
          </p>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[560px] text-sm">
              <caption className="sr-only">Data sources</caption>
              <thead>
                <tr className="border-b border-panel text-left text-xs uppercase tracking-wide text-muted">
                  <th scope="col" className="py-2">What</th>
                  <th scope="col" className="py-2">Source</th>
                  <th scope="col" className="py-2">Licence</th>
                </tr>
              </thead>
              <tbody>
                {data.data_sources.map((row) => (
                  <tr key={row.group} className="border-b border-panel/60">
                    <th scope="row" className="py-2 pr-3 text-left font-medium text-ink">{row.group}</th>
                    <td className="py-2 pr-3 text-ink">{row.source}</td>
                    <td className="py-2 text-muted">{row.licence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* ---------------- Models ---------------- */}
        <section id="performance" className="mt-6 card p-6">
          <h2 className="text-xl font-bold text-navy">Model performance</h2>
          <p className="mt-1 text-sm text-muted">
            {metrics.validation.test}; grid search with {metrics.validation.cv}. Neighbouring
            100 m places are nearly identical, so a random split would overstate skill.
            Train rows {metrics.validation.train_rows.toLocaleString()}, test rows{" "}
            {metrics.validation.test_rows.toLocaleString()}.
          </p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <caption className="sr-only">Test-set metrics for the five severity models</caption>
              <thead>
                <tr className="border-b border-panel text-left text-xs uppercase tracking-wide text-muted">
                  <th scope="col" className="py-2">Model</th>
                  {MODEL_COLUMNS.map(([key, label]) => (
                    <th key={key} scope="col" className="py-2">{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {metrics.models.map((row) => (
                  <tr key={row.model} className="border-b border-panel/60">
                    <th scope="row" className="py-2.5 text-left font-medium text-ink">
                      {row.model}
                      {row.model === metrics.best_model && (
                        <span className="ml-2 rounded bg-teal/30 px-2 py-0.5 text-[10px] font-bold uppercase text-navy">best</span>
                      )}
                    </th>
                    {MODEL_COLUMNS.map(([key]) => (
                      <td key={key} className="py-2.5 text-navy">{fmt(row[key])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-[11px] text-muted">
            CSI counts Medium and High together as "flood". Brier: lower is better. The map uses{" "}
            {metrics.map_model} (best tree model).
          </p>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <div>
              <h3 className="mb-3 text-sm font-bold text-navy">Confusion matrix: {metrics.best_model}</h3>
              <ConfusionMatrix matrix={best.confusion_matrix} labels={metrics.class_names} />
            </div>
            <div className="overflow-x-auto">
              <h3 className="mb-3 text-sm font-bold text-navy">Per-class performance: {metrics.best_model}</h3>
              <table className="w-full text-xs">
                <thead className="text-left text-muted">
                  <tr className="border-b border-panel">
                    <th className="py-2">Class</th>
                    <th className="py-2">Precision</th>
                    <th className="py-2">Recall</th>
                    <th className="py-2">F1</th>
                    <th className="py-2">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.class_names.map((cls) => {
                    const m = best.per_class[cls];
                    return (
                      <tr key={cls} className="border-b border-panel/40">
                        <td className="py-2 font-medium text-ink">{cls}</td>
                        <td className="py-2">{fmt(m.precision)}</td>
                        <td className="py-2">{fmt(m.recall)}</td>
                        <td className="py-2">{fmt(m["f1-score"])}</td>
                        <td className="py-2 text-muted">{m.support.toLocaleString()}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* ---------------- Spatial transfer ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">Leave-one-district-out</h2>
          <p className="mt-1 text-xs text-muted">
            Train on two districts, test on the third: does the model work in a district it never saw?
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[560px] text-xs">
              <thead className="text-left text-muted">
                <tr className="border-b border-panel">
                  <th className="py-2">Held-out district</th>
                  {Object.keys(Object.values(lodo)[0] || {}).map((model) => (
                    <th key={model} className="py-2">{model} (F1)</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(lodo).map(([district, models]) => (
                  <tr key={district} className="border-b border-panel/40">
                    <td className="py-2 font-medium text-ink">{district}</td>
                    {Object.entries(models).map(([model, r]) => (
                      <td key={model} className="py-2 text-navy">{fmt(r.f1_macro)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* ---------------- Classes + drivers ---------------- */}
        <section className="mt-6 grid gap-6 lg:grid-cols-2">
          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Severity classes</h2>
            <div className="mt-4">
              <BarChart
                data={metrics.class_names.map((cls) => ({
                  label: cls, value: metrics.class_counts[cls] || 0, color: CLASS_COLORS[cls],
                }))}
                caption="Every 100 m place in the dataset"
              />
            </div>
            <div className="mt-5">
              <BarChart
                data={metrics.class_names.map((cls) => ({
                  label: cls, value: dataset.training_class_counts[cls] || 0, color: CLASS_COLORS[cls],
                }))}
                caption="Class-stratified training sample"
              />
            </div>
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">What drives the prediction</h2>
            <p className="mt-1 text-xs text-muted">
              {data.feature_importance.importance_type} - {data.feature_importance.source}
            </p>
            <div className="mt-4">
              <BarChart
                data={data.feature_importance.factors.slice(0, 10).map((f) => ({
                  label: f.feature,
                  value: f.importance,
                  color: "#c9a7e8",
                }))}
                caption="Top 10 real factors"
                digits={3}
              />
            </div>
          </div>
        </section>

        {/* ---------------- Risk matrix (6 towns x 5 scenarios) ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">Risk index across scenarios</h2>
          <p className="mt-1 text-xs text-muted">
            Team-heuristic index for the six towns under five rainfall scenarios. Inputs are real
            (CHIRPS rainfall percentiles, elevation, distance to river and past floods around each
            town); weights, thresholds and water level are placeholders in risk_config.yaml.
          </p>
          <div className="mt-4">
            <RiskMatrix />
          </div>
        </section>

        {/* ---------------- Result PNGs ---------------- */}
        {data.result_images.length > 0 && (
          <section className="mt-6 card p-6">
            <h2 className="text-lg font-bold text-navy">Result images</h2>
            <p className="mt-1 text-xs text-muted">
              Produced by scripts/train_real_severity.py, served read-only.
            </p>
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {data.result_images.map((name) => (
                <figure key={name} className="rounded-xl border border-panel p-2">
                  <img
                    src={`/static/${name}`}
                    alt={IMAGE_DESCRIPTIONS[name] || `Result image ${name}`}
                    loading="lazy"
                    className="w-full rounded-lg bg-white"
                  />
                  <figcaption className="mt-2 break-words text-[11px] text-muted">{name}</figcaption>
                </figure>
              ))}
            </div>
          </section>
        )}

        {/* ---------------- Pipeline ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">Pipeline</h2>
          <ol className="mt-4 space-y-3">
            {data.pipeline.map((step) => (
              <li key={step.step} className="flex gap-3">
                <span
                  className={`grid h-7 w-7 shrink-0 place-items-center rounded-full text-xs font-bold ${
                    step.status === "done" ? "bg-teal text-storm" : "bg-panel text-muted"
                  }`}
                  aria-hidden="true"
                >
                  {step.step}
                </span>
                <div>
                  <p className="text-sm font-semibold text-ink">
                    {step.name}{" "}
                    <span
                      className={`ml-1 rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                        step.status === "done" ? "bg-teal/30 text-navy" : "bg-warn-soft text-warn"
                      }`}
                    >
                      {step.status}
                    </span>
                  </p>
                  <p className="text-xs text-muted">{step.script}</p>
                  {step.note && <p className="mt-1 text-xs text-ink">{step.note}</p>}
                </div>
              </li>
            ))}
          </ol>
        </section>

        {/* ---------------- Limitations ---------------- */}
        <section className="mt-6 grid gap-6 lg:grid-cols-2">
          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Limitations</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-ink">
              {data.limitations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Planned / future work</h2>
            <p className="mt-1 text-xs text-muted">Not built yet.</p>
            <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-ink">
              {data.planned_work.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </section>

        {/* ---------------- References ---------------- */}
        <section id="references" className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">References</h2>
          <ul className="mt-3 space-y-4">
            {data.references.map((ref) => (
              <li key={ref.citation} className="border-l-4 border-teal pl-4">
                <p className="text-sm font-medium text-ink">{ref.citation}</p>
                <p className="mt-1 text-xs text-muted">{ref.note}</p>
              </li>
            ))}
          </ul>
        </section>
      </main>

      <Footer config={config} />
    </>
  );
}
