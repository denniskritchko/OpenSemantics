/** Show a model token readably: quote it and make whitespace visible. */
export function formatToken(token: string): string {
  const shown = token.replace(/\n/g, "⏎").replace(/\t/g, "→");
  return shown.trim() === "" ? `"${shown.replace(/ /g, "␣")}"` : `"${shown.trim()}"`;
}

/** Probability as a percentage, with enough digits to tell small values apart. */
export function formatPct(p: number | null | undefined): string {
  if (p == null) return "—";
  return `${(p * 100).toFixed(p < 0.1 ? 2 : 1)}%`;
}

/** A duration in seconds as "45 s" or "2 min 5 s". */
export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const rest = s % 60;
  return rest ? `${Math.floor(s / 60)} min ${rest} s` : `${s / 60} min`;
}
