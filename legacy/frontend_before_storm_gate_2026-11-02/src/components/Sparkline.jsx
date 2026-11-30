/**
 * Tiny inline sparkline for the five scenarios.
 * Colour follows the trend (up = coral, otherwise teal) and every
 * sparkline is labelled "across scenarios" with an accessible summary.
 */
export default function Sparkline({
  values = [],
  labels = [],
  tone = "auto",
  width = 150,
  height = 40,
  ariaLabel,
}) {
  if (!values.length) return null;

  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const padding = 4;

  const points = values.map((value, index) => {
    const x =
      padding +
      (index * (width - padding * 2)) / Math.max(values.length - 1, 1);
    const y = height - padding - ((value - min) / span) * (height - padding * 2);
    return { x, y, value, label: labels[index] };
  });

  const path = points
    .map((point, index) => `${index === 0 ? "M" : "L"}${point.x.toFixed(1)},${point.y.toFixed(1)}`)
    .join(" ");

  const rising = values[values.length - 1] > values[0];
  const stroke =
    tone === "auto" ? (rising ? "#E5736A" : "#75DDDF") : tone;

  const summary =
    ariaLabel ||
    `Across scenarios: ${points
      .map((point) => `${point.label} ${point.value}`)
      .join(", ")}`;

  return (
    <figure className="mt-3">
      <svg
        width="100%"
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={summary}
        className="overflow-visible"
      >
        <path
          d={path}
          fill="none"
          stroke={stroke}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        {points.map((point) => (
          <circle
            key={point.label}
            cx={point.x}
            cy={point.y}
            r="2.5"
            fill="#ffffff"
            stroke={stroke}
            strokeWidth="1.5"
          />
        ))}
      </svg>
      <figcaption className="mt-1 text-[10px] uppercase tracking-wide text-muted">
        across scenarios
      </figcaption>
    </figure>
  );
}
