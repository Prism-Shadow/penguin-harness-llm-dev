/**
 * RSI (recursive self-improvement) of a finished run's learning rate: the rules the handler
 * holds an RSI assist to, and what it shows of one.
 *
 * The user presses 「RSI 自进化」 on a finished run that has an eval loss curve (the baseline).
 * The Agent reads the baseline's curves, forms a hypothesis about its learning rate and asks the
 * handler for round 1 with a new learning rate and its reason. The handler, not the Agent, starts
 * the run: the baseline's own config with only `learning_rate` changed, under the next free
 * `<stem>-rsi-<n>` name, through the one launch path every run takes. The Agent waits for it with
 * the Skill's `watch`, reads round 1's results back, and from them decides round 2 the same way
 * — that is the recursion. It ends by naming the best run with a few sentences for the user.
 *
 * So an RSI changes the learning rate and nothing else, runs at most RSI_MAX_ROUNDS rounds, one at
 * a time, never while the user has stopped it, and every number it shows is read from a run's
 * own files.
 */
import { parseFlatYaml } from "./config-check.js";
import { readFlatYaml } from "./config-yaml.js";
import { RUN_NAME } from "./run-names.js";
import type { CurvePoint, RsiEntry, RsiRecord, RunCurves, RunSummary } from "./types.js";

export const RSI_MAX_ROUNDS = 2;
/** The most eval loss points an entry carries. */
export const RSI_CURVE_POINTS = 24;
/** The learning rates a round may try. */
export const LR_MIN = 1e-7;
export const LR_MAX = 1e-2;
/** The longest reason or summary the handler keeps. */
export const RSI_TEXT_CAP = 800;

/** The baseline's name without its trailing `-base-<n>` or `-<n>`: `router-base-1` → `router`. */
export function rsiStem(baseline: string): string {
  const stripped = baseline.replace(/-base(?:-\d{1,4})?$/, "");
  const stem = stripped !== baseline ? stripped : baseline.replace(/-\d{1,4}$/, "");
  return (stem === "" ? baseline : stem).slice(0, 100);
}

/** The next free `<stem>-rsi-<n>`: `router-rsi-1`, `router-rsi-2`, then on for a later RSI of the same stem. */
export function rsiRunName(baseline: string, taken: ReadonlySet<string>): string {
  const stem = rsiStem(baseline);
  for (let n = 1; n < 10_000; n++) {
    const name = `${stem}-rsi-${n}`;
    if (RUN_NAME.test(name) && !taken.has(name)) return name;
  }
  return `${stem}-rsi-${Date.now().toString(36)}`;
}

/**
 * A learning rate as YAML 1.1 reads a float: `5.0e-5`, never `5e-5`, which PyYAML takes for a
 * string.
 */
export function formatLr(lr: number): string {
  const [mantissa = "0", exponent = "0"] = lr.toExponential().split("e");
  const m = mantissa.includes(".") ? mantissa : `${mantissa}.0`;
  return `${m}e${exponent.startsWith("-") || exponent.startsWith("+") ? exponent : `+${exponent}`}`;
}

/** The YAML with `learning_rate` set to `lr`: its own line rewritten, or one appended. */
export function withLearningRate(yaml: string, lr: number): string {
  const line = `learning_rate: ${formatLr(lr)}`;
  const { entries } = parseFlatYaml(yaml);
  const at = entries.find((e) => e.key === "learning_rate");
  if (at === undefined) return `${yaml.replace(/\s*$/, "")}\n${line}\n`;
  const lines = yaml.split(/\r?\n/);
  lines[at.line - 1] = line;
  return lines.join("\n");
}

/** The learning rate a config sets, or null. */
export function readLr(configText: string | null): number | null {
  if (configText === null) return null;
  const raw = readFlatYaml(configText).learning_rate;
  const n = raw === undefined ? Number.NaN : Number(raw);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** A learning rate from a request body: a number or a numeric string. */
export function parseLr(v: unknown): number | null {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v.trim()) : Number.NaN;
  return Number.isFinite(n) ? n : null;
}

const same = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));

export type RoundRefusal = "rsi_not_running" | "rsi_rounds_used" | "rsi_round_running" | "bad_lr" | "lr_tried" | "bad_why";

/**
 * Whether the next round may start: the RSI runs and was not stopped, has a round left, its last
 * round has ended, and the learning rate is in range and new to it. Null when it may.
 */
export function roundRefusal(o: {
  record: RsiRecord;
  running: boolean;
  lastStatus: RunSummary["status"] | "missing" | null;
  lr: number | null;
  why: string;
}): RoundRefusal | null {
  if (!o.running || o.record.stopped) return "rsi_not_running";
  if (o.record.rounds.length >= RSI_MAX_ROUNDS) return "rsi_rounds_used";
  if (o.lastStatus === "queued" || o.lastStatus === "running") return "rsi_round_running";
  if (o.lr === null || o.lr < LR_MIN || o.lr > LR_MAX) return "bad_lr";
  const tried = [o.record.baseLr, ...o.record.rounds.map((r) => r.lr)].filter((x): x is number => x !== null);
  if (tried.some((x) => same(x, o.lr!))) return "lr_tried";
  if (o.why.trim() === "" || o.why.length > RSI_TEXT_CAP) return "bad_why";
  return null;
}

/** The eval loss points, at most `cap`, the first, the last and the best always among them. */
export function evalCurve(points: readonly CurvePoint[], cap = RSI_CURVE_POINTS): [number, number][] {
  const all = points.filter((p) => p.evalLoss !== null).map((p): [number, number] => [p.step, p.evalLoss!]);
  if (all.length <= cap) return all;
  const best = all.reduce((b, p) => (p[1] < b[1] ? p : b));
  const keep = new Set<[number, number]>([all[0]!, all[all.length - 1]!, best]);
  const stride = (all.length - 1) / (cap - 1);
  for (let i = 0; keep.size < cap && i < cap; i++) keep.add(all[Math.round(i * stride)]!);
  return all.filter((p) => keep.has(p));
}

/** One entry of the view: what the record says of the run, and what its files say. */
export function rsiEntry(o: {
  round: number;
  run: string;
  lr: number | null;
  why: string | null;
  summary: RunSummary | null;
  curves: RunCurves | null;
  link: string | null;
}): RsiEntry {
  const evals = o.curves === null ? [] : o.curves.points.filter((p) => p.evalLoss !== null);
  const best = evals.length === 0 ? null : evals.reduce((b, p) => (p.evalLoss! < b.evalLoss! ? p : b));
  return {
    round: o.round,
    run: o.run,
    lr: o.lr,
    why: o.why,
    status: o.summary?.status ?? "missing",
    step: o.summary?.step ?? null,
    totalSteps: o.summary?.totalSteps ?? null,
    latestLoss: o.summary?.latestLoss ?? null,
    bestEvalLoss: best?.evalLoss ?? o.summary?.bestEvalLoss ?? null,
    bestEvalStep: best?.step ?? null,
    evalLoss: o.curves === null ? [] : evalCurve(o.curves.points),
    link: o.link,
  };
}

/** The finished entry with the lowest best eval loss; null while none has one. */
export function bestEntry(entries: readonly RsiEntry[]): string | null {
  let best: RsiEntry | null = null;
  for (const e of entries) {
    if (e.status !== "done" || e.bestEvalLoss === null) continue;
    if (best === null || e.bestEvalLoss < best.bestEvalLoss!) best = e;
  }
  return best?.run ?? null;
}

const fmt = (v: number | null, digits = 4) => (v === null ? "?" : Number(v.toFixed(digits)).toString());

/** A run's curves as a few lines the Agent reads: the training loss's way down, every eval point, the best. */
export function curveDigest(entry: RsiEntry, curves: RunCurves | null): string {
  const losses = (curves?.points ?? []).filter((p) => p.loss !== null);
  const first = losses[0];
  const last = losses[losses.length - 1];
  const min = losses.length === 0 ? null : losses.reduce((b, p) => (p.loss! < b.loss! ? p : b));
  const lines = [
    `${entry.run}: learning_rate ${entry.lr === null ? "not set (LlamaFactory's default)" : formatLr(entry.lr)}, ${entry.status}, step ${entry.step ?? "?"} of ${entry.totalSteps ?? "?"}.`,
    first !== undefined && last !== undefined
      ? `  Training loss: ${fmt(first.loss)} at step ${first.step} → ${fmt(last.loss)} at step ${last.step} (lowest ${fmt(min?.loss ?? null)} at step ${min?.step ?? "?"}).`
      : "  Training loss: not logged.",
    entry.evalLoss.length > 0
      ? `  Eval loss (step: value): ${entry.evalLoss.map(([s, v]) => `${s}: ${fmt(v)}`).join(", ")}; best ${fmt(entry.bestEvalLoss)} at step ${entry.bestEvalStep ?? "?"}.`
      : "  Eval loss: none.",
  ];
  return lines.join("\n");
}
