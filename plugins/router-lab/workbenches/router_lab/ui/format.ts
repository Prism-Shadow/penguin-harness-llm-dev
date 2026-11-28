/** Number formats the tabs share; every one returns "—" for a missing value. */
export const DASH = "—";

const ok = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n);

export const cny = (n: unknown, digits = 2) => (ok(n) ? `${n < 0 ? "-" : ""}¥${Math.abs(n).toFixed(digits)}` : DASH);
export const pct = (n: unknown, digits = 1) => (ok(n) ? `${(n * 100).toFixed(digits)}%` : DASH);
export const signedPct = (n: unknown, digits = 1) => (ok(n) ? `${n >= 0 ? "+" : ""}${(n * 100).toFixed(digits)} pt` : DASH);
export const fixed = (n: unknown, digits = 3) => (ok(n) ? n.toFixed(digits) : DASH);
export const int = (n: unknown) => (ok(n) ? Math.round(n).toLocaleString("en-US") : DASH);
export const ms = (n: unknown) => (ok(n) ? (n >= 1000 ? `${(n / 1000).toFixed(1)} s` : `${Math.round(n)} ms`) : DASH);

export function since(iso: string | undefined, until?: string): string {
  if (!iso) return DASH;
  const start = Date.parse(iso);
  const end = until ? Date.parse(until) : Date.now();
  if (!Number.isFinite(start) || !Number.isFinite(end)) return DASH;
  const s = Math.max(0, Math.round((end - start) / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${m}:${String(sec).padStart(2, "0")}`;
}

export const sci = (n: unknown) => (ok(n) ? (Math.abs(n) < 1e-3 && n !== 0 ? n.toExponential().replace(/\.?0+e/, "e").replace("e-", "e-") : String(n)) : DASH);
