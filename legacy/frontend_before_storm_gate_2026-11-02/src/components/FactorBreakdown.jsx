import { useEffect, useState } from "react";
import api from "../api.js";

const FACTOR_LABELS = {
  rainfall: "Rainfall (7-day)",
  water_level: "Water level",
  elevation: "Low elevation",
  distance_to_river: "Near river",
  historical_floods: "Past floods",
};

const CLASS_STYLES = {
  Low: { bg: "#dcfce7", fg: "#166534" },
  Medium: { bg: "#fef9c3", fg: "#854d0e" },
  High: { bg: "#ffedd5", fg: "#9a3412" },
  Critical: { bg: "#fee2e2", fg: "#991b1b" },
};

export default function FactorBreakdown({ riskIndex }) {
  if (!riskIndex || !riskIndex.factors) return null;
  const factors = riskIndex.factors;
  const weights = riskIndex.weights || {};
  const rows = Object.keys(factors).map((key) => ({
    key,
    label: FACTOR_LABELS[key] || key,
    value: factors[key],
    weight: weights[key] ?? 0,
  }));
  return (
    <section className="card p-6">
      <h2 className="text-lg font-bold text-navy">What adds to the risk</h2>
      <p className="mt-1 text-xs text-muted">
        Five normalised factors, weighted and summed (0-1). Weights are
        placeholders - team to confirm.
      </p>
      <ul className="mt-4 space-y-3" role="img"
        aria-label={`Risk factors: ${rows.map((r) => `${r.label} ${r.value}`).join(", ")}`}>
        {rows.map((row) => (
          <li key={row.key} className="text-xs">
            <div className="mb-1 flex items-center justify-between">
              <span className="font-medium text-ink">{row.label}</span>
              <span className="text-muted">
                {row.value.toFixed(4)} of {row.weight.toFixed(2)}
              </span>
            </div>
            <div className="h-3 w-full overflow-hidden rounded-full bg-panel">
              <div
                className="h-full rounded-full bg-cta-start transition-all duration-500"
                style={{ width: `${Math.min(100, (row.value / 1) * 100)}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[11px] text-muted">
        Each bar shows the normalised factor (0-1); the number on the right is
        its contribution after weighting.
      </p>
    </section>
  );
}
