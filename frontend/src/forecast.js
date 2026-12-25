/** The three severity classes: one colour and one meaning each, on every map, list and chart. */
export const LEVELS = {
  High: { color: "#e2555f", meaning: "a quarter or more of the land under water" },
  Medium: { color: "#e8c66a", meaning: "5 to 25% of the land under water" },
  Low: { color: "#3d5468", meaning: "little or no flooding" },
};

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

/** The forecast days that are not over yet, with how many villages are warned on each. */
export function daysAhead(data) {
  return (data?.forecast?.counts || [])
    .map((c, index) => ({ day: c.day, index, high: c.High, medium: c.Medium, warned: c.High + c.Medium, name: dayName(c.day, data.today) }))
    .filter((d) => d.day >= data.today);
}

/** The day with the most warnings (the earliest one if two are equal). */
export const worstDay = (days) => days.reduce((worst, d) => (d.warned > worst.warned ? d : worst), days[0]);

export const percent = (share) => (share < 0.01 ? "under 1%" : `${Math.round(share * 100)}%`);
