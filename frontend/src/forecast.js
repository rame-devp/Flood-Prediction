/** What the site says about a village and day, from the AI's chance of flooding (limits: core/hybrid.py). */
export const STATUS = {
  expected: { color: "#e2555f", label: "Flooding expected", short: "Expected", meaning: "50% chance or more" },
  alert: { color: "#e8c66a", label: "On alert", short: "On alert", meaning: "25 to 50% chance" },
  none: { color: "#3d5468", label: "No flooding expected", short: "Not expected", meaning: "under 25% chance" },
};

/** The three severity classes, one colour each on every chart. */
export const LEVELS = { High: { color: "#e2555f" }, Medium: { color: "#e8c66a" }, Low: { color: "#3d5468" } };

const asDate = (day) => new Date(`${day}T00:00:00`);
const format = (day, options) => asDate(day).toLocaleDateString("en-GB", options);
export const shortDate = (day) => format(day, { day: "numeric", month: "short" });
export const longDate = (day) => format(day, { day: "numeric", month: "long" });
export const fullDate = (day) => format(day, { day: "numeric", month: "short", year: "numeric" });
export const monthYear = (day) => format(day, { month: "long", year: "numeric" });

function dayName(day, today) {
  const ahead = Math.round((asDate(day) - asDate(today)) / 86400000);
  return ["Today", "Tomorrow"][ahead] || format(day, { weekday: "long" });
}

/** The forecast days that are not over yet, with how many villages are expected to flood or on alert. */
export function daysAhead(data) {
  return (data?.forecast?.counts || [])
    .map((c, index) => ({ ...c, index, name: dayName(c.day, data.today) }))
    .filter((d) => d.day >= data.today);
}

/** The day with the most floods expected, then the most alerts (the earliest one if two are equal). */
export const worstDay = (days) =>
  days.reduce((worst, d) => ((d.expected - worst.expected || d.alert - worst.alert) > 0 ? d : worst), days[0]);

const villages = (n) => `${n} ${n === 1 ? "village" : "villages"}`;

/** The forecast for one day in one clear sentence. */
export function headline({ name, expected, alert }) {
  if (expected) return `${name}: flooding expected in ${villages(expected)}${alert ? `, ${alert} more on alert` : ""}`;
  return alert ? `${name}: ${villages(alert)} on flood alert` : `${name}: no flooding expected`;
}

export const percent = (share) => (share < 0.01 ? "under 1%" : `${Math.round(share * 100)}%`);
