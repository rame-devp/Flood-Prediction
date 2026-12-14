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
  Low: { bg: "rgba(127,209,176,.15)", fg: "#9fe3c8" },
  Medium: { bg: "rgba(232,198,106,.15)", fg: "#f0d58e" },
  High: { bg: "rgba(240,151,90,.15)", fg: "#f5b88a" },
  Critical: { bg: "rgba(239,107,115,.15)", fg: "#f6a5ab" },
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
        Five normalised factors, weighted and summed (0-1). Rainfall, elevation,
        distance to river and past floods are real; water level and the weights
        are placeholders - team to confirm.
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
