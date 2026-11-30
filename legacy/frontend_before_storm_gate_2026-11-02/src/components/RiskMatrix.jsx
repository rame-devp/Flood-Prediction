import { useEffect, useState } from "react";
import api from "../api.js";

const CLASS_STYLES = {
  Low: { bg: "#dcfce7", fg: "#166534" },
  Medium: { bg: "#fef9c3", fg: "#854d0e" },
  High: { bg: "#ffedd5", fg: "#9a3412" },
  Critical: { bg: "#fee2e2", fg: "#991b1b" },
};

export default function RiskMatrix() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api
      .riskMatrix()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  if (error) {
    return (
      <p role="alert" className="text-alert-urgent-ink">
        Could not load the risk matrix: {error}
      </p>
    );
  }
  if (!data) {
    return <p role="status" className="text-muted">Loading risk matrix…</p>;
  }

  const locations = [...new Set(data.records.map((r) => r.location))];
  const scenarios = [...new Set(data.records.map((r) => r.scenario))];
  const lookup = {};
  for (const row of data.records) {
    lookup[`${row.location}|${row.scenario}`] = row;
  }

  return (
    <section className="card p-6">
      <h2 className="text-lg font-bold text-navy">Risk index: 6 towns × 5 scenarios</h2>
      <p className="mt-1 text-xs text-muted">
        Team-heuristic index (0-1) for each town under each scenario. All values
        are placeholders - team to confirm.
      </p>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[520px] border-collapse text-xs">
          <thead>
            <tr className="border-b border-panel text-left text-muted">
              <th scope="col" className="py-2 pr-3">Town</th>
              {scenarios.map((s) => (
                <th key={s} scope="col" className="py-2 px-2 text-center">{s}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {locations.map((loc) => (
              <tr key={loc} className="border-b border-panel/60">
                <th scope="row" className="py-2 pr-3 font-medium text-ink text-left">{loc}</th>
                {scenarios.map((s) => {
                  const cell = lookup[`${loc}|${s}`];
                  const style = cell ? (CLASS_STYLES[cell.risk_level] || {}) : {};
                  return (
                    <td
                      key={s}
                      className="py-2 px-2 text-center font-semibold"
                      style={cell ? { background: style.bg, color: style.fg } : {}}
                    >
                      {cell ? cell.risk_index.toFixed(4) : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[11px] text-muted">
        Low &lt; 0.42 · Medium 0.42-0.50 · High 0.50-0.62 · Critical ≥ 0.62.
      </p>
    </section>
  );
}
