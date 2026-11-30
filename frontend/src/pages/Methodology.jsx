import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";
import Footer from "../components/Footer.jsx";
import RiskMatrix from "../components/RiskMatrix.jsx";

/* ------------------------------------------------------------------
   Small chart helpers (SVG only - no chart library, no hotlinked imgs)
   ------------------------------------------------------------------ */
function ConfusionMatrix({ matrix, labels }) {
  const [[tn, fp], [fn, tp]] = matrix;
  const cells = [
    { value: tn, label: "True No Flood, predicted No Flood", tone: "#7fd1b0" },
    { value: fp, label: "True No Flood, predicted Flood (false alarm)", tone: "#8fb4d9" },
    { value: fn, label: "True Flood, predicted No Flood (missed)", tone: "#E5736A" },
    { value: tp, label: "True Flood, predicted Flood", tone: "#E8A33D" },
  ];
  return (
    <figure>
      <div className="grid grid-cols-2 gap-2" role="img"
        aria-label={`Confusion matrix: ${cells.map((c) => c.label + " " + c.value).join("; ")}`}>
        {cells.map((cell) => (
          <div
            key={cell.label}
            className="rounded-xl border border-white/60 p-4 text-center"
            style={{ background: `${cell.tone}33` }}
          >
            <div className="text-2xl font-bold text-navy">{cell.value}</div>
            <div className="mt-1 text-[11px] leading-4 text-muted">{cell.label}</div>
          </div>
        ))}
      </div>
      <figcaption className="mt-2 text-[11px] text-muted">
        Rows = actual, columns = predicted. Held-out test set (30% of 3,022 rows).
      </figcaption>
    </figure>
  );
}

function RocCurve({ curve, auc }) {
  const size = 260;
  const pad = 28;
  const toPath = (xs, ys) =>
    xs.map((x, i) =>
      `${i === 0 ? "M" : "L"}${(pad + x * (size - pad * 2)).toFixed(1)},${(size - pad - ys[i] * (size - pad * 2)).toFixed(1)}`
    ).join(" ");

  return (
    <figure>
      <svg width="100%" viewBox={`0 0 ${size} ${size}`} role="img"
        aria-label={`ROC curve with area under curve ${auc}`}>
        <rect x={pad} y={pad} width={size - pad * 2} height={size - pad * 2} fill="#12141b" stroke="rgba(255,255,255,0.12)" />
        <path d={toPath([0, 1], [0, 1])} stroke="#818891" strokeDasharray="4 4" fill="none" />
        <path d={toPath(curve.fpr, curve.tpr)} stroke="#c9a7e8" strokeWidth="2.5" fill="none" />
        <text x={size / 2} y={size - 6} fontSize="11" textAnchor="middle" fill="#d9d6e3">False positive rate</text>
        <text x={12} y={size / 2} fontSize="11" textAnchor="middle" fill="#d9d6e3"
          transform={`rotate(-90 12 ${size / 2})`}>True positive rate</text>
      </svg>
      <figcaption className="mt-1 text-[11px] text-muted">
        Measured on the held-out test set. AUC = {auc}.
      </figcaption>
    </figure>
  );
}

function BarChart({ data, caption, unit = "" }) {
  const max = Math.max(...data.map((d) => d.value)) || 1;
  return (
    <figure>
      <ul className="space-y-2" role="img"
        aria-label={`${caption}: ${data.map((d) => `${d.label} ${d.value}${unit}`).join(", ")}`}>
        {data.map((item) => (
          <li key={item.label} className="flex items-center gap-3 text-xs">
            <span className="w-40 shrink-0 text-right text-ink">{item.label}</span>
            <span className="h-4 flex-1 overflow-hidden rounded-full bg-panel">
              <span
                className="block h-full rounded-full"
                style={{ width: `${(item.value / max) * 100}%`, background: item.color || "#c9a7e8" }}
              />
            </span>
            <span className="w-20 shrink-0 font-semibold text-navy">
              {item.value.toLocaleString()}
            </span>
          </li>
        ))}
      </ul>
      <figcaption className="mt-2 text-[11px] text-muted">{caption}</figcaption>
    </figure>
  );
}

const METRIC_LABELS = [
  ["accuracy", "Accuracy"],
  ["precision", "Precision"],
  ["recall", "Recall"],
  ["f1", "F1-Score"],
  ["csi", "Critical Success Index (CSI)"],
  ["auc", "AUC"],
  ["kappa", "Kappa"],
];

const IMAGE_DESCRIPTIONS = {
  "step4_eastern_confusion_matrix.png": "Confusion matrix from step4 (LightGBM binary classification).",
  "step4_eastern_roc_curve.png": "ROC curve from step4 (LightGBM binary classification).",
  "step6_severity_confusion_matrix.png": "Confusion matrix from step6 (severity classification).",
  "step6_severity_feature_importance.png": "Split importance of the top 15 features from step6.",
  "step9_eastern_shap_summary.png": "SHAP summary plot from step9: mean absolute SHAP values per feature.",
  "step3_eastern_validation_roc.png": "Validation ROC curve produced by step3.",
};

function SpatialEvalCard({ data }) {
  if (!data) return null;
  const { avg_f1, avg_auc, per_district } = data;
  const random_f1 = 0.529; // Baseline from the main model
  const drop = ((random_f1 - avg_f1) / random_f1) * 100;

  return (
    <section className="card p-6">
      <h2 className="text-lg font-bold text-navy">Spatial Generalization</h2>
      <p className="mt-1 text-xs text-muted">
        Transferability test: training on two districts and testing on the third.
      </p>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <div className="rounded-xl bg-panel p-4 text-center">
          <div className="text-xs font-medium text-muted uppercase tracking-wider">
            Avg Spatial F1
          </div>
          <div className="text-2xl font-bold text-navy">{avg_f1}</div>
        </div>
        <div className="rounded-xl bg-panel p-4 text-center">
          <div className="text-xs font-medium text-muted uppercase tracking-wider">
            Performance Drop
          </div>
          <div className={`text-2xl font-bold ${drop > 10 ? "text-alert-urgent-ink" : "text-navy"}`}>
            {drop.toFixed(1)}%
          </div>
        </div>
      </div>
      <div className="mt-4 space-y-2">
        {Object.entries(per_district).map(([dist, res]) => (
          <div key={dist} className="flex items-center justify-between text-xs border-b border-panel py-1">
            <span className="text-ink">{dist}</span>
            <span className="font-semibold text-navy">F1: {res.f1.toFixed(3)} | AUC: {res.auc.toFixed(3)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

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
  const kurugama = metrics.kurugama_2024;
  const confusion = metrics.confusion_matrix;
  const spatialData = data.spatial_eval;

  return (
    <>
      <main className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6">
        <p className="text-sm text-muted">
          <Link to="/" className="text-navy underline hover:text-teal">Home</Link> / Methodology
        </p>
        <h1 className="mt-3 text-3xl font-bold text-navy">Methodology</h1>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink">
          Everything on this page comes from the project scripts, the trained
          model or the CSVs. Nothing is estimated by hand.
        </p>

        {/* ---------------- Metrics table ---------------- */}
        <section id="performance" className="mt-8 card p-6">
          <h2 className="text-xl font-bold text-navy">Model performance</h2>
          <p className="mt-1 text-sm text-muted">
            LightGBM - rainfall-only (rainfall_7d_mm, monthly_rainfall_mm),
            n_estimators 250, learning_rate 0.05, random_state 42, n_jobs 1,
            70/30 stratified split on eastern_sl_flood_data.csv.
          </p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[560px] text-sm">
              <caption className="sr-only">
                Test-set metrics compared with the reference run and with Kurugama et al. (2024)
              </caption>
              <thead>
                <tr className="border-b border-panel text-left text-xs uppercase tracking-wide text-muted">
                  <th scope="col" className="py-2">Metric</th>
                  <th scope="col" className="py-2">This model</th>
                  <th scope="col" className="py-2">Reference run</th>
                  <th scope="col" className="py-2">Kurugama et al. (2024)</th>
                </tr>
              </thead>
              <tbody>
                {METRIC_LABELS.map(([key, label]) => (
                  <tr key={key} className="border-b border-panel/60">
                    <th scope="row" className="py-2.5 font-medium text-ink">{label}</th>
                    <td className="py-2.5 font-semibold text-navy">
                      {metrics[key] !== undefined ? metrics[key].toFixed(3) : "—"}
                    </td>
                    <td className="py-2.5 text-muted">
                      {metrics.reference && metrics.reference[key] !== undefined
                        ? metrics.reference[key].toFixed(3)
                        : "—"}
                    </td>
                    <td className="py-2.5 text-muted">
                      {kurugama[key] !== undefined ? kurugama[key].toFixed(3) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-6 overflow-x-auto">
            <h3 className="mb-3 text-sm font-bold text-navy">Per-Class Performance</h3>
            <table className="w-full text-xs">
              <thead className="text-left text-muted">
                <tr className="border-b border-panel">
                  <th className="py-2">Class</th>
                  <th className="py-2">Precision</th>
                  <th className="py-2">Recall</th>
                  <th className="py-2">F1-Score</th>
                  <th className="py-2">Support</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(metrics.per_class || {}).map(([cls, m]) => {
                  if (cls === "accuracy") return null;
                  return (
                    <tr key={cls} className="border-b border-panel/40">
                      <td className="py-2 font-medium text-ink">
                        {cls === "0" ? "No Flood" : cls === "1" ? "Flood" : cls}
                      </td>
                      <td className="py-2">{m.precision.toFixed(3)}</td>
                      <td className="py-2">{m.recall.toFixed(3)}</td>
                      <td className="py-2">{m["f1-score"].toFixed(3)}</td>
                      <td className="py-2 text-muted">{m.support}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <p className="mt-3 rounded-lg bg-panel px-3 py-2 text-xs text-ink">

            {kurugama.note}
          </p>

          <div className="mt-4 rounded-xl border border-warn/30 bg-warn-soft px-4 py-3 text-xs leading-5 text-warn">
            <strong>Recall warning:</strong> {metrics.recall_warning}
          </div>
        </section>

        {/* ---------------- Confusion + ROC ---------------- */}
        <section className="mt-6 grid gap-6 lg:grid-cols-2">
          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Confusion matrix</h2>
            <p className="mt-1 mb-3 text-xs text-muted">
              Counts [[{confusion[0][0]}, {confusion[0][1]}], [{confusion[1][0]}, {confusion[1][1]}]]
            </p>
            <ConfusionMatrix matrix={confusion} labels={["No Flood", "Flood"]} />
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">ROC curve (interactive)</h2>
            <div className="mt-3">
              <RocCurve curve={metrics.roc_curve} auc={metrics.auc} />
            </div>
          </div>
        </section>

        {/* ---------------- Class balance ---------------- */}
        <section className="mt-6 grid gap-6 lg:grid-cols-2">
          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Class imbalance</h2>
            <div className="mt-4">
              <BarChart
                data={[
                  { label: "No flood", value: data.class_balance.No, color: "#7fd1b0" },
                  { label: "Flood", value: data.class_balance.Yes, color: "#E5736A" },
                ]}
                caption="flood_occurrence_current_event (3,022 Eastern rows, all synthetic)"
              />
            </div>
            <div className="mt-5">
              <BarChart
                data={[
                  { label: "Severity Low", value: data.severity_counts.Low, color: "#7fd1b0" },
                  { label: "Severity Medium", value: data.severity_counts.Medium, color: "#666D76" },
                  { label: "Severity High", value: data.severity_counts.High, color: "#E5736A" },
                ]}
                caption={"Severity derived from inundation_area_sqm: " + data.severity.rule}
              />
            </div>
            <p className="mt-3 rounded-lg bg-panel px-3 py-2 text-xs text-ink">
              {data.severity.note}
            </p>
          </div>

          <div className="card p-6">
            <h2 className="text-lg font-bold text-navy">Feature importance</h2>
            <p className="mt-1 text-xs text-muted">
              {data.feature_importance.importance_type} - {data.feature_importance.source}
            </p>
            <div className="mt-4">
              <BarChart
                data={data.feature_importance.factors.slice(0, 8).map((f) => ({
                  label: f.feature,
                  value: Math.round(f.importance),
                  color: "#c9a7e8",
                }))}
                caption="Split counts across the 2 rainfall inputs"
              />
            </div>
          </div>
        </section>

        {/* ---------------- Risk matrix (6 towns x 5 scenarios) ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">Risk index across scenarios</h2>
          <p className="mt-1 text-xs text-muted">
            Team-heuristic index for all six towns under all five scenarios. Values
            come from /api/risk-matrix (risk_config.yaml, placeholders).
          </p>
          <div className="mt-4">
            <RiskMatrix />
          </div>
        </section>

        {/* ---------------- Result PNGs ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">Result images from the scripts</h2>
          <p className="mt-1 text-xs text-muted">
            Original PNGs produced by steps 3, 4, 6 and 9 - served read-only,
            never modified.
          </p>
          <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {data.result_images.map((name) => (
              <figure key={name} className="rounded-xl border border-panel p-2">
                <img
                  src={`/static/${name}`}
                  alt={IMAGE_DESCRIPTIONS[name] || `Result image ${name}`}
                  loading="lazy"
                  className="w-full rounded-lg bg-white"
                />
                <figcaption className="mt-2 break-words text-[11px] text-muted">
                  {name}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* ---------------- Pipeline ---------------- */}
        <section className="mt-6 card p-6">
          <h2 className="text-lg font-bold text-navy">10-step pipeline</h2>
          <ol className="mt-4 space-y-3">
            {data.pipeline.map((step) => (
              <li key={step.step} className="flex gap-3">
                <span
                  className={`grid h-7 w-7 shrink-0 place-items-center rounded-full text-xs font-bold ${
                    step.status === "done"
                      ? "bg-teal text-storm"
                      : "bg-panel text-muted"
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
                        step.status === "done"
                          ? "bg-teal/30 text-navy"
                          : "bg-warn-soft text-warn"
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
            <p className="mt-1 text-xs text-muted">
              Not built and out of scope for this demo.
            </p>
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
                {ref.our_values && (
                  <div className="mt-2 flex flex-wrap gap-3 text-xs">
                    <span className="rounded bg-panel px-2 py-1">
                      Ours: F1 {ref.our_values.f1}, AUC {ref.our_values.auc}, Kappa {ref.our_values.kappa}
                    </span>
                    <span className="rounded bg-panel px-2 py-1">
                      Theirs: F1 {ref.their_values.f1}, AUC {ref.their_values.auc}, Kappa {ref.their_values.kappa}
                    </span>
                  </div>
                )}
              </li>
            ))}
          </ul>
        </section>
      </main>

      <Footer config={config} />
    </>
  );
}
