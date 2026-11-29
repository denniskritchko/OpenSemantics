/** Show a model token readably: quote it and make whitespace visible. */
export function formatToken(token: string): string {
  const shown = token.replace(/\n/g, "⏎").replace(/\t/g, "→");
  return shown.trim() === "" ? `"${shown.replace(/ /g, "␣")}"` : `"${shown.trim()}"`;
}
