/** Number and time formats the tabs share; each returns "—" for a missing value. */
export const DASH = "—";

const ok = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n);

export const fixed = (n: unknown, digits = 4) => (ok(n) ? n.toFixed(digits) : DASH);

/** A loss: four decimals, or an exponent once it is too small for them to show. */
export const loss = (n: unknown) => (!ok(n) ? DASH : n !== 0 && Math.abs(n) < 1e-3 ? n.toExponential(1) : n.toFixed(4));

/** A value of any magnitude in a few characters: 0.4057, 1.2e-5, 12,800. */
export function compact(n: unknown): string {
  if (!ok(n)) return DASH;
  const a = Math.abs(n);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return n.toExponential(2).replace(/\.?0+e/, "e");
  if (Number.isInteger(n)) return n.toLocaleString("en-US");
  return Number(n.toPrecision(4)).toString();
}

/** A learning rate the way configs write it: 1e-4, 5.5e-5 (and plain numbers from 0.01 up). */
export function rate(n: unknown): string {
  if (!ok(n)) return DASH;
  if (n === 0) return "0";
  if (Math.abs(n) >= 0.01) return compact(n);
  return n.toExponential(1).replace(/\.0e/, "e");
}

export function progress(step: number | null, total: number | null): string {
  if (step === null) return DASH;
  return total === null ? String(step) : `${step} / ${total}`;
}

/** How long ago an ISO time was, in the page's language. */
export function ago(iso: string | null, lang: "zh" | "en", now = Date.now()): string {
  if (iso === null) return DASH;
  const then = Date.parse(iso);
  if (!Number.isFinite(then)) return DASH;
  const s = Math.round((then - now) / 1000);
  const fmt = new Intl.RelativeTimeFormat(lang === "zh" ? "zh-CN" : "en", { numeric: "auto" });
  const a = Math.abs(s);
  if (a < 60) return fmt.format(s, "second");
  if (a < 3600) return fmt.format(Math.round(s / 60), "minute");
  if (a < 86400) return fmt.format(Math.round(s / 3600), "hour");
  return fmt.format(Math.round(s / 86400), "day");
}

/** The full local time of an ISO time, for a tooltip. */
export function when(iso: string | null, lang: "zh" | "en"): string {
  if (iso === null) return DASH;
  const t = Date.parse(iso);
  return Number.isFinite(t) ? new Date(t).toLocaleString(lang === "zh" ? "zh-CN" : "en-US") : DASH;
}

/** A path under the home folder written as ~/…, the way a terminal shows it. */
export function tildify(p: string, home: string | null): string {
  if (home === null || home === "" || home === "/") return p;
  if (p === home) return "~";
  return p.startsWith(`${home}/`) ? `~${p.slice(home.length)}` : p;
}
