import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import api from "../api.js";
import FloodStory from "../components/FloodStory.jsx";
import Footer from "../components/Footer.jsx";
import { LEVELS, fullDate, percent } from "../forecast.js";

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
                    style={i === j ? { background: `${LEVELS[labels[i]].color}33` } : undefined}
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
                style={{ width: `${(Math.max(item.value, 0) / max) * 100}%`, background: item.color || "#c9a7e8" }}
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

const HYBRID = "Hybrid: LightGBM + two-branch network";

/** How the live forecast works and how it did on dates it had never seen. */
function EarlyWarningResults({ data }) {
  const { rows, test, models, importance } = data;
  const head = "py-2 text-right font-medium";
  const cell = "py-2 text-right tabular-nums text-navy";
  const count = (n) => n.toLocaleString();
  return (
    <section id="early-warning" className="card mt-8 p-6">
      <h2 className="text-xl font-bold text-navy">The AI early warning</h2>
      <div className="mt-3 max-w-[75ch] space-y-3 text-sm leading-6 text-ink">
        <p>
          For each village and day, two AI models look at the same facts and their answers are averaged. The deep-learning
          half is a network with two branches: a Bi-LSTM reads the last 30 days of rain and river flow, and dense layers read
          35 land factors and what the satellite saw last in the village, its neighbours and the whole region. The
          machine-learning half is LightGBM. The answer is a chance of flooding (5% or more of the village's visible land under
          water). From 50% the site says "flooding expected", from 25% "on alert". The level is the size of the flood: Medium
          is 5 to 25% of the land, High is 25% or more.
        </p>
        <p>
          In the test, every year was predicted by models that had learned only from the years before it. We made every
          choice on 2019 to 2023 ({count(rows.chosen_on_2019_2023)} village-dates) and then tested on 2024 onward (
          {count(rows.test_2024_on)} village-dates). The models running on this site have learned from all{" "}
          {count(rows.all)}, up to {fullDate(test.to)}.
        </p>
      </div>

      <div className="mt-6 overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm">
          <caption className="pb-2 text-left font-bold text-navy">Compared with the other models</caption>
          <thead>
            <tr className="border-b border-map-border text-xs text-muted">
              <th scope="col" className="py-2 text-left font-medium">Model</th>
              <th scope="col" className={head}>PR-AUC 2019–23 (to choose)</th>
              <th scope="col" className={head}>PR-AUC 2024 on</th>
              <th scope="col" className={head}>CSI</th>
              <th scope="col" className={head}>AUC</th>
              <th scope="col" className={head}>Macro-F1</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model} className={`border-b border-panel ${m.model === HYBRID ? "bg-lilac/10" : ""}`}>
                <th scope="row" className="py-2 pl-1 pr-4 text-left font-medium text-ink">
                  {m.model}
                  {m.model === HYBRID && <span className="ml-2 text-xs font-semibold text-lilac">used on the site</span>}
                </th>
                {[m.chosen_on, m.flood_pr_auc, m.csi_flood, m.auc_ovr_macro, m.f1_macro].map((v, i) => (
                  <td key={i} className={cell}>{fmt(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 max-w-[75ch] text-xs leading-5 text-muted">
        PR-AUC says how well a model puts flooded villages above dry ones; pure guessing scores about 0.02. CSI = floods
        caught ÷ (caught + missed + false alarms), with a warning from a 25% chance. Higher is better everywhere. A gap of
        about 0.02 or less between two models can be luck.
      </p>

      <div className="mt-8 grid gap-8 lg:grid-cols-2">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="pb-2 text-left font-bold text-navy">Issued 1 to 3 days ahead, 2024 on</caption>
            <thead>
              <tr className="border-b border-map-border text-xs text-muted">
                <th scope="col" className="py-2 text-left font-medium">Forecast made</th>
                <th scope="col" className={head}>Caught</th>
                <th scope="col" className={head}>False alarms</th>
                <th scope="col" className={head}>CSI</th>
              </tr>
            </thead>
            <tbody>
              {[["1 day ahead", "1_days_ahead"], ["2 days ahead", "2_days_ahead"], ["3 days ahead", "3_days_ahead"], ["Simple guess", "simple_guess"]].map(([label, key]) => (
                <tr key={key} className="border-b border-panel">
                  <th scope="row" className="py-2 text-left font-medium text-ink">{label}</th>
                  <td className={cell}>{count(test.all[key].found)} of {count(test.all[key].flooded)}</td>
                  <td className={cell}>{percent(test.all[key].false_alarm_share)} of warnings</td>
                  <td className={cell}>{fmt(test.all[key].csi)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs leading-5 text-muted">
            Uses the rain forecasts that were really available on the day, and river flow held at its last known value. The
            simple guess says a village stays as the last satellite picture showed it.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="pb-2 text-left font-bold text-navy">Is the chance honest? 3 days ahead, 2024 on</caption>
            <thead>
              <tr className="border-b border-map-border text-xs text-muted">
                <th scope="col" className="py-2 text-left font-medium">The AI said</th>
                <th scope="col" className={head}>It really flooded</th>
                <th scope="col" className={head}>Village-dates</th>
              </tr>
            </thead>
            <tbody>
              {test.chance_check_3_days_ahead.map((b) => (
                <tr key={b.band} className="border-b border-panel">
                  <th scope="row" className="py-2 text-left font-medium tabular-nums text-ink">{percent(b.said)}</th>
                  <td className={cell}>{percent(b.happened)}</td>
                  <td className={cell}>{count(b.village_dates)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs leading-5 text-muted">
            The two columns should be close. Where more flooded than the AI said, its chance was too low. Nothing was adjusted
            on these years.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="pb-2 text-left font-bold text-navy">What each level turned out to be, 3 days ahead</caption>
            <thead>
              <tr className="border-b border-map-border text-xs text-muted">
                <th scope="col" className="py-2 text-left font-medium">The AI said</th>
                <th scope="col" className={head}>Flooded (5% or more)</th>
                <th scope="col" className={head}>Badly (25% or more)</th>
                <th scope="col" className={head}>Village-dates</th>
              </tr>
            </thead>
            <tbody>
              {["High", "Medium", "Low"].map((level) => {
                const seen = test.levels_3_days_ahead[level];
                return (
                  <tr key={level} className="border-b border-panel">
                    <th scope="row" className="py-2 text-left font-medium text-ink">{level}</th>
                    <td className={cell}>{percent(seen.flooded)}</td>
                    <td className={cell}>{percent(seen.flooded_a_quarter_or_more)}</td>
                    <td className={cell}>{count(seen.village_dates)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-2 text-xs leading-5 text-muted">
            The level is the size of the flood if it comes. The chance beside it says how sure the AI is that it comes.
          </p>
        </div>

        <div>
          <h3 className="mb-3 text-sm font-bold text-navy">What the forecast depends on</h3>
          <BarChart
            data={importance.map((d) => ({ label: d.input, value: d.skill_lost }))}
            caption="Flood skill (PR-AUC) lost when one kind of input is shuffled, 2026. Below zero: no help that year."
            digits={3}
          />
        </div>
      </div>
    </section>
  );
}

const LIVE_STEPS = [
  ["Rain falling now", "A new picture from the weather satellites every 10 minutes. It reaches this site about 15 to 20 minutes after it was taken."],
  ["The AI forecast", "Made when the site starts, every 3 hours, every 30 minutes while it rains, and at once when rain starts in a district. It takes one to two minutes."],
  ["Alerts", "Sent after a forecast when rain has started in a district, or when flooding is newly expected in a village."],
  ["Flooded land", "New radar pictures are looked for with every forecast. The radar satellites pass over a village every 5 to 12 days."],
];

/** What moves by itself while the site runs, and the test of the newest input, the rain the satellites measure. */
function StaysLive({ test }) {
  const head = "py-2 text-right font-medium";
  const cell = "py-2 text-right tabular-nums text-navy";
  const change = (r, value) => `${value(r.model_alone)} → ${value(r.with_satellites)}`;
  return (
    <section id="live" className="mt-6 card p-6">
      <h2 className="text-xl font-bold text-navy">How it stays live</h2>
      <dl className="mt-4 max-w-[75ch] space-y-3 text-sm leading-6">
        {LIVE_STEPS.map(([name, text]) => (
          <div key={name} className="sm:grid sm:grid-cols-[10rem_1fr]">
            <dt className="font-semibold text-navy">{name}</dt>
            <dd className="text-ink">{text}</dd>
          </div>
        ))}
      </dl>

      <div className="mt-8 overflow-x-auto">
        <table className="w-full min-w-[560px] text-sm">
          <caption className="pb-2 text-left font-bold text-navy">Does the rain the satellites measure help the AI?</caption>
          <thead>
            <tr className="border-b border-map-border text-xs text-muted">
              <th scope="col" className="py-2 text-left font-medium">Forecast made</th>
              <th scope="col" className={head}>Floods caught</th>
              <th scope="col" className={head}>False alarms</th>
              <th scope="col" className={head}>PR-AUC</th>
            </tr>
          </thead>
          <tbody>
            {test.results.map((r) => (
              <tr key={`${r.days_ahead} ${r.made}`} className="border-b border-panel">
                <th scope="row" className="py-2 text-left font-medium text-ink">
                  {r.days_ahead} {r.days_ahead > 1 ? "days" : "day"} ahead, {r.made}
                </th>
                <td className={cell}>{change(r, (x) => x.found)}</td>
                <td className={cell}>{change(r, (x) => x.false_alarms)}</td>
                <td className={cell}>{change(r, (x) => fmt(x.pr_auc))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 max-w-[75ch] text-sm leading-6 text-ink">
        A little, for the next day: fewer false alarms, and slightly fewer floods caught. Two and three days ahead it makes no
        real difference. The site uses it because it also sees rain that the weather model missed.
      </p>
      <p className="mt-2 max-w-[75ch] text-xs leading-5 text-muted">
        Left of each arrow: rain from the weather model alone. Right: joined with the rain the satellites measured in the last
        8 days, as this site does. The floods of {test.seasons.join(" and ")} were forecast again, each time by models that had
        learned only from the years before: {test.dates} satellite dates, {test.village_dates.toLocaleString()} village-dates,{" "}
        {test.flooded.toLocaleString()} of them flooded. In the morning, today's rain is still a forecast. In the evening it
        has fallen.
      </p>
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

  // links such as /methodology#references: the section only exists once the data is here
  useEffect(() => {
    if (data) document.getElementById(window.location.hash.slice(1))?.scrollIntoView({ behavior: "instant" });
  }, [data]);

  if (error) {
    return (
      <>
        <main className="mx-auto max-w-3xl px-6 py-16">
          <p role="alert" className="text-alert-urgent-ink">{error}</p>
          <Link to="/" className="text-navy underline">Back home</Link>
        </main>
        <Footer notice={config?.notice} />
      </>
    );
  }

  if (!data) {
    return (
      <>
        <main className="mx-auto max-w-3xl px-6 py-16">
          <p role="status" className="text-muted">Loading methodology…</p>
        </main>
        <Footer notice={config?.notice} />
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
        <h1 className="font-display mt-3 text-[2.4rem] leading-[1.05] text-navy sm:text-[3.4rem]">How it works</h1>
        <p className="mt-2 max-w-3xl text-sm leading-6 text-ink">
          Everything on this page is read from the real-data pipeline and the
          models trained on it. No synthetic rows are used, and nothing is
          estimated by hand.
        </p>

        <EarlyWarningResults data={data.early_warning} />
        <StaysLive test={data.early_warning.measured_rain} />

        {/* ---------------- Dataset ---------------- */}
        <section id="dataset" className="mt-6 card p-6">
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
          <h2 className="text-xl font-bold text-navy">Severity models: how often a place floods</h2>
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
                  label: cls, value: metrics.class_counts[cls] || 0, color: LEVELS[cls].color,
                }))}
                caption="Every 100 m place in the dataset"
              />
            </div>
            <div className="mt-5">
              <BarChart
                data={metrics.class_names.map((cls) => ({
                  label: cls, value: dataset.training_class_counts[cls] || 0, color: LEVELS[cls].color,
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
                    width={1050}
                    height={1050} // reserves the space, so links to the sections below land in the right place
                    loading="lazy"
                    className="h-auto w-full rounded-lg bg-white"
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
                    step.status === "planned" ? "bg-panel text-muted" : "bg-teal text-storm"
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
                        step.status === "planned" ? "bg-warn-soft text-warn" : "bg-teal/30 text-navy"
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
              <li key={ref.citation}>
                <p className="text-sm font-medium text-ink">{ref.citation}</p>
                <p className="mt-1 text-xs text-muted">{ref.note}</p>
              </li>
            ))}
          </ul>
        </section>

        <FloodStory />
      </main>

      <Footer notice={config?.notice} />
    </>
  );
}
