/**
 * Run directories (one experiment each, in the layout the pipeline writes) and what the routes
 * read out of them: which steps have output, the dataset's per-source table and gates, the
 * checkpoints, the predictions and the metrics. The files are the truth; state only lists the
 * runs and how each was made.
 */
import fs from "node:fs";
import path from "node:path";
import { badRequest, conflict, notFound } from "./errors.js";
import { copyTree, countLines, isDir, isFile, readJson, readJsonl, subdirs, writeFileAtomic } from "./files.js";
import { readTrainerLog } from "./jobs.js";
import type { Method } from "./recipes.js";
import type { Job, RunMeta, Settings, State } from "./types.js";

export const BUNDLED_RUN = "bundled-v1";

export const runDir = (settings: Settings, run: string) => path.join(settings.runRoot, run);

export function findRun(state: State, run: string): RunMeta {
  const meta = state.runs.find((item) => item.id === run);
  if (!meta)
    throw notFound("no_run", `No run ${run}`, `Create it first: POST /runs {"from":"bundled"} or {"from":"new","id":"${run}"}.`);
  return meta;
}

/** The bundled dataset snapshot inside the package, or null when the package carries none. */
export function bundledData(packageDir: string | null): string | null {
  if (packageDir === null) return null;
  const dir = path.join(packageDir, "data");
  return isFile(path.join(dir, "llamafactory", "dataset_info.json")) ? dir : null;
}

/** Copies the snapshot into a run directory; an existing run of that id is left as it is. */
export function materializeBundled(snapshot: string, dir: string): void {
  if (isFile(path.join(dir, "llamafactory", "dataset_info.json"))) return;
  copyTree(snapshot, dir);
}

export type StepName = "collect" | "answer" | "label" | "train" | "predict" | "evaluate";

/** What each step needs on disk before it can start, and the error when it is missing. */
export function requireInput(dir: string, step: StepName, meta: RunMeta): void {
  const need = (file: string, code: string, message: string, next: string) => {
    if (!isFile(path.join(dir, file))) throw conflict(code, message, next);
  };
  if (meta.source === "bundled" && (step === "collect" || step === "answer" || step === "label"))
    throw conflict(
      "bundled_run",
      `Run ${meta.id} is the bundled dataset, which is already labeled`,
      'Train on it as it is, or create a new run (POST /runs {"from":"new"}) to build a dataset.',
    );
  if (step === "answer")
    need("candidates.jsonl", "missing_candidates", "This run has no candidates yet", `Collect first: POST /runs/${meta.id}/steps/collect.`);
  if (step === "label")
    need("answers.jsonl", "missing_answers", "This run has no answers yet", `Answer first: POST /runs/${meta.id}/steps/answer.`);
  if (step === "train" || step === "predict")
    need(
      "llamafactory/dataset_info.json",
      "missing_dataset",
      "This run has no LlamaFactory dataset yet",
      `Label first: POST /runs/${meta.id}/steps/label.`,
    );
}

export interface RunView extends RunMeta {
  dir: string;
  counts: { candidates: number; answers: number; labeled: number };
  ready: { candidates: boolean; answers: boolean; labeled: boolean; dataset: boolean; outcomes: boolean };
  checkpoints: number;
}

export function runView(meta: RunMeta, settings: Settings): RunView {
  const dir = runDir(settings, meta.id);
  const has = (file: string) => isFile(path.join(dir, file));
  return {
    ...meta,
    dir,
    counts: {
      candidates: countLines(path.join(dir, "candidates.jsonl")),
      answers: countLines(path.join(dir, "answers.jsonl")),
      labeled: countLines(path.join(dir, "labeled.jsonl")),
    },
    ready: {
      candidates: has("candidates.jsonl"),
      answers: has("answers.jsonl"),
      labeled: has("labeled.jsonl"),
      dataset: has("llamafactory/dataset_info.json"),
      outcomes: has("outcomes_test.jsonl"),
    },
    checkpoints: subdirs(path.join(dir, "checkpoints")).length,
  };
}

interface Labeled {
  id: string;
  source?: string;
  /** The cheap tier's right answers out of 3, under the first labeling's name or the tiers'. */
  flash_correct?: number | string;
  cheap_correct?: number | string;
  low_correct?: number | string;
  hy4_correct?: boolean;
  difficulty?: number;
  split?: string;
  excluded_reason?: string | null;
}

/** The cheap tier's right answers out of 3, as the pipeline writes them: `k/3` as text, a count, or a share. */
export function flashCount(value: unknown): number | null {
  if (typeof value === "number") return value <= 1 && !Number.isInteger(value) ? Math.round(value * 3) : value;
  if (typeof value === "string") {
    const match = /^(\d+)\s*\/\s*3$/.exec(value.trim());
    if (match) return Number(match[1]);
    const n = Number(value);
    if (Number.isFinite(n)) return n <= 1 && !Number.isInteger(n) ? Math.round(n * 3) : n;
  }
  return null;
}

export interface SourceRow {
  source: string;
  /** Items with every answer recorded. */
  n: number;
  /** The cheap tier's first-sample accuracy, and its mean over the three samples. */
  cheapFirst: number | null;
  cheapMean: number | null;
  /** The strong tier's accuracy. */
  strong: number | null;
  /** Shares of items the cheap tier got right 3/3, 0/3, and in between. */
  cheap3of3: number | null;
  cheap0of3: number | null;
  cheapMixed: number | null;
  /** Shares of the labels 0, 0.33, 0.67, 1. */
  labels: [number, number, number, number];
  spendCny: number | null;
}

export interface Gates {
  /** Cheap tier wrong at least once while the strong tier is right: must be at least 25%. */
  cheapMissStrongHit: number | null;
  /** Cheap tier right in all three samples: must be at most 65%. */
  cheapAlwaysRight: number | null;
  ok: boolean;
}

export interface DatasetStats {
  total: number;
  /** `excluded`: kept out of training (both tiers wrong, a failed call); `unanswered`: not labeled yet. */
  splits: { train: number; val: number; test: number; excluded: number; unanswered: number };
  /** Label counts in train+val and in test, for 0, 0.33, 0.67 and 1. */
  histogram: { trainVal: [number, number, number, number]; test: [number, number, number, number] };
  sources: SourceRow[];
  gates: Gates;
  spentCny: number | null;
  /** The pipeline's own stats.json, as written. */
  stats: Record<string, unknown> | null;
}

const LABEL_KEYS = ["0.00", "0.33", "0.67", "1.00"] as const;
const bucket = (k: number) => Math.max(0, Math.min(3, 3 - k)) as 0 | 1 | 2 | 3;
const numOrNull = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

/**
 * A stats.json number under the first of its names that is there: the tiers' generic names
 * (`cheap_*`, `strong_*`), their efforts (`low_*`, `high_*`), or the first labeling's models
 * (`flash_*`, `hy4_*`). `*` in a name stands for each prefix.
 */
function statOf(block: Record<string, unknown>, ...names: string[]): number | null {
  const prefixes: Record<string, readonly string[]> = { cheap: ["cheap", "low", "flash"], strong: ["strong", "high", "hy4"] };
  for (const name of names) {
    const expanded = Object.entries(prefixes).reduce(
      (list, [tier, alts]) => list.flatMap((n) => (n.includes(`{${tier}}`) ? alts.map((alt) => n.replace(`{${tier}}`, alt)) : [n])),
      [name],
    );
    for (const key of expanded) {
      const value = numOrNull(block[key]);
      if (value !== null) return value;
    }
  }
  return null;
}

/**
 * The Data tab's numbers: split sizes and the histogram counted from labeled.jsonl; the
 * per-source table, the gates and the spend as the pipeline's stats.json states them.
 */
export function datasetStats(dir: string): DatasetStats | null {
  const labeled = readJsonl<Labeled>(path.join(dir, "labeled.jsonl"));
  const stats = readJson<Record<string, unknown>>(path.join(dir, "stats.json"));
  if (labeled.length === 0 && stats === null) return null;
  const splits = { train: 0, val: 0, test: 0, excluded: 0, unanswered: 0 };
  const zero = (): [number, number, number, number] => [0, 0, 0, 0];
  const histogram = { trainVal: zero(), test: zero() };
  for (const row of labeled) {
    const k = flashCount(row.cheap_correct ?? row.low_correct ?? row.flash_correct);
    if (row.split === "test") splits.test++;
    else if (row.split === "val") splits.val++;
    else if (row.split === "train") splits.train++;
    else if (row.excluded_reason === "unanswered") splits.unanswered++;
    else splits.excluded++;
    if (k === null) continue;
    if (row.split === "test") histogram.test[bucket(k)]++;
    else if (row.split === "train" || row.split === "val") histogram.trainVal[bucket(k)]++;
  }
  const bySource = (stats?.by_source ?? {}) as Record<string, Record<string, unknown>>;
  const sources: SourceRow[] = Object.entries(bySource).map(([source, b]) => {
    const hist = (b.label_hist ?? {}) as Record<string, unknown>;
    const counts = LABEL_KEYS.map((key) => numOrNull(hist[key]) ?? 0);
    const total = counts.reduce((a, c) => a + c, 0);
    return {
      source,
      n: numOrNull(b.complete) ?? total,
      cheapFirst: statOf(b, "{cheap}_first_acc"),
      cheapMean: statOf(b, "{cheap}_mean_acc"),
      strong: statOf(b, "{strong}_acc"),
      cheap3of3: statOf(b, "{cheap}_3of3"),
      cheap0of3: statOf(b, "{cheap}_0of3"),
      cheapMixed: statOf(b, "{cheap}_mixed"),
      labels: counts.map((c) => (total === 0 ? 0 : c / total)) as [number, number, number, number],
      spendCny: numOrNull(b.spend_cny),
    };
  });
  const g = (stats?.gates ?? {}) as Record<string, unknown>;
  const miss = statOf(g, "{cheap}_wrong_{strong}_right_share");
  const always = statOf(g, "{cheap}_always_right_share");
  const gates: Gates = {
    cheapMissStrongHit: miss,
    cheapAlwaysRight: always,
    ok: typeof g.pass === "boolean" ? g.pass : miss !== null && always !== null && miss >= 0.25 && always <= 0.65,
  };
  return { total: labeled.length, splits, histogram, sources, gates, spentCny: spendOf(dir, stats), stats };
}

/** The labeling spend: summed from answers.jsonl when present, else what stats.json says. */
export function spendOf(dir: string, stats: Record<string, unknown> | null): number | null {
  const answers = path.join(dir, "answers.jsonl");
  if (isFile(answers)) {
    let total = 0;
    for (const row of readJsonl<{ cost_cny?: unknown }>(answers)) if (typeof row.cost_cny === "number") total += row.cost_cny;
    return total;
  }
  if (stats === null) return null;
  for (const key of ["spent_cny", "spend_cny", "total_cost_cny", "cost_cny", "spend"]) {
    const value = stats[key];
    if (typeof value === "number") return value;
    if (value && typeof value === "object") {
      const inner = value as Record<string, unknown>;
      for (const k of ["total_cny", "total", "cny"]) if (typeof inner[k] === "number") return inner[k] as number;
    }
  }
  return null;
}

/** What train writes beside a checkpoint: how it was made, for the list and for predict/serve. */
export interface CheckpointMeta {
  name: string;
  method: Method;
  jobId: string;
  startedAt: string;
  args: Record<string, unknown>;
}

export const META_FILE = "router-lab.json";

export function writeCheckpointMeta(dir: string, meta: CheckpointMeta): void {
  writeFileAtomic(path.join(dir, "checkpoints", meta.name, META_FILE), `${JSON.stringify(meta, null, 2)}\n`);
}

export function readCheckpointMeta(dir: string, name: string): CheckpointMeta | null {
  return readJson<CheckpointMeta>(path.join(dir, "checkpoints", name, META_FILE));
}

export interface CheckpointView {
  name: string;
  method: Method | null;
  status: Job["status"] | "unknown";
  jobId: string | null;
  startedAt: string | null;
  args: Record<string, unknown>;
  finalLoss: number | null;
  steps: number | null;
  /** Weights saved (the model or the adapter). */
  complete: boolean;
  predictions: boolean;
  metrics: string[];
}

const WEIGHTS = ["model.safetensors", "adapter_model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"];

export function hasWeights(dir: string): boolean {
  return WEIGHTS.some((file) => isFile(path.join(dir, file)));
}

export function checkpointViews(dir: string, jobs: readonly Job[]): CheckpointView[] {
  const metrics = metricNames(dir);
  return subdirs(path.join(dir, "checkpoints"))
    .map((name): CheckpointView => {
      const meta = readCheckpointMeta(dir, name);
      const job = meta ? jobs.find((item) => item.id === meta.jobId) : undefined;
      const ckpt = path.join(dir, "checkpoints", name);
      const log = readTrainerLog(path.join(ckpt, "trainer_log.jsonl"));
      const losses = log.points.filter((p) => p.loss !== null);
      return {
        name,
        method: meta?.method ?? null,
        status: job?.status ?? (hasWeights(ckpt) ? ("succeeded" as const) : ("unknown" as const)),
        jobId: meta?.jobId ?? null,
        startedAt: meta?.startedAt ?? null,
        args: meta?.args ?? {},
        finalLoss: losses.length > 0 ? losses[losses.length - 1]!.loss : null,
        steps: log.points.length > 0 ? log.points[log.points.length - 1]!.step : null,
        complete: hasWeights(ckpt),
        predictions: isFile(predictionsFile(dir, name)),
        metrics: metrics.filter((m) => m === name || m.startsWith(`${name}.`)),
      };
    })
    .sort((a, b) => (b.startedAt ?? "").localeCompare(a.startedAt ?? ""));
}

export function requireCheckpoint(dir: string, name: string): CheckpointMeta & { path: string } {
  const ckpt = path.join(dir, "checkpoints", name);
  if (!isDir(ckpt)) throw notFound("no_checkpoint", `No checkpoint ${name}`, `GET /runs/<run>/checkpoints lists them.`);
  if (!hasWeights(ckpt))
    throw conflict("checkpoint_incomplete", `Checkpoint ${name} has no saved weights`, "Wait for its training job to succeed, or train again.");
  const meta = readCheckpointMeta(dir, name);
  const method: Method = meta?.method ?? (isFile(path.join(ckpt, "adapter_model.safetensors")) ? "lora" : "full");
  return { name, method, jobId: meta?.jobId ?? "", startedAt: meta?.startedAt ?? "", args: meta?.args ?? {}, path: ckpt };
}

export const predictionsFile = (dir: string, name: string) => path.join(dir, "predictions", `${name}.jsonl`);

/** Metrics files are `<run>/metrics/<name>.json`; the name is the checkpoint, plus a suffix when there are several. */
export function metricNames(dir: string): string[] {
  const at = path.join(dir, "metrics");
  if (!isDir(at)) return [];
  return fs
    .readdirSync(at)
    .filter((file) => file.endsWith(".json") && isFile(path.join(at, file)))
    .map((file) => file.slice(0, -".json".length))
    .sort();
}

export function readMetrics(dir: string, name: string): Record<string, unknown> {
  if (!/^[a-z0-9][a-z0-9.-]{0,80}$/.test(name)) throw badRequest("invalid_name", "Not a metrics name", "GET /runs/<run>/metrics lists them.");
  const metrics = readJson<Record<string, unknown>>(path.join(dir, "metrics", `${name}.json`));
  if (metrics === null) throw notFound("no_metrics", `No metrics ${name}`, `Evaluate first: POST /runs/<run>/steps/evaluate.`);
  return metrics;
}

interface AlpacaRow {
  id?: unknown;
  instruction?: unknown;
  input?: unknown;
  output?: unknown;
}

/** The ids of a split's rows in the order LlamaFactory reads them. */
export function splitIds(dir: string, file: string, split: "val" | "test"): string[] {
  const rows = readJson<AlpacaRow[]>(path.join(dir, "llamafactory", file));
  if (Array.isArray(rows) && rows.length > 0 && rows.every((row) => typeof row.id === "string"))
    return rows.map((row) => row.id as string);
  // Without ids in the rows: the labeled file's order of that split, as label wrote them.
  const labeled = readJsonl<Labeled>(path.join(dir, "labeled.jsonl")).filter(
    (row) => row.split === split && (split === "test" || !row.excluded_reason),
  );
  return labeled.map((row) => row.id);
}

/** The first number in a generated answer, times `scale`, clamped to [0, 1]; null when there is none. */
export function parseScore(text: unknown, scale = 1): number | null {
  if (typeof text !== "string") return null;
  const match = /-?\d+(?:\.\d+)?|-?\.\d+/.exec(text.replace(/<think>[\s\S]*?<\/think>/g, ""));
  if (!match) return null;
  const n = Number(match[0]) * scale;
  return Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : null;
}

export interface ConvertResult {
  rows: number;
  unparsed: number;
}

/**
 * Joins LlamaFactory's `generated_predictions.jsonl` (one `{prompt, predict, label}` per row, in
 * dataset order) of each split back to the question ids and writes the contract's
 * `<run>/predictions/<name>.jsonl` (`{id, score}`). An unparseable answer scores 1 — routed to
 * the strong tier, the safe side — and is counted.
 */
export function convertPredictions(
  dir: string,
  name: string,
  splits: readonly { split: "val" | "test"; file: string; generated: string }[],
  /** What a generated number is worth as a score: 1/3 for the count target's 0–3. */
  scale = 1,
): ConvertResult {
  const out: string[] = [];
  let unparsed = 0;
  for (const s of splits) {
    const ids = splitIds(dir, s.file, s.split);
    const generated = readJsonl<{ predict?: unknown }>(s.generated);
    if (generated.length !== ids.length)
      throw new Error(`${s.split}: ${generated.length} predictions for ${ids.length} rows; the split and the predictions do not line up`);
    generated.forEach((row, i) => {
      let score = parseScore(row.predict, scale);
      if (score === null) {
        unparsed++;
        score = 1;
      }
      out.push(JSON.stringify({ id: ids[i], score, split: s.split }));
    });
  }
  writeFileAtomic(predictionsFile(dir, name), `${out.join("\n")}\n`);
  writeFileAtomic(
    path.join(dir, "predictions", `${name}.meta.json`),
    `${JSON.stringify({ readout: "generate", rows: out.length, unparsed, writtenAt: new Date().toISOString() }, null, 2)}\n`,
  );
  return { rows: out.length, unparsed };
}

interface ScoreRow {
  index?: unknown;
  id?: unknown;
  score?: unknown;
  probs?: unknown;
}

/**
 * The scorer's output (`tools/score.py`: one `{index, id, score, probs}` per row of a split, in
 * the split's order) joined to the question ids and written as `<run>/predictions/<name>.jsonl`
 * (`{id, score, split, probs}`). A row whose id or position does not match the split fails it.
 */
export function convertScores(dir: string, name: string, splits: readonly { split: "val" | "test"; file: string; scores: string }[]): ConvertResult {
  const out: string[] = [];
  for (const s of splits) {
    const ids = splitIds(dir, s.file, s.split);
    const rows = readJsonl<ScoreRow>(s.scores);
    if (rows.length !== ids.length)
      throw new Error(`${s.split}: ${rows.length} scores for ${ids.length} rows; the split and the scores do not line up`);
    rows.forEach((row, i) => {
      if ((row.index !== undefined && row.index !== i) || (typeof row.id === "string" && row.id !== ids[i]))
        throw new Error(`${s.split}: score ${i} belongs to ${String(row.id ?? row.index)}, not ${ids[i]}`);
      if (typeof row.score !== "number" || !Number.isFinite(row.score)) throw new Error(`${s.split}: score ${i} is not a number`);
      const probs = Array.isArray(row.probs) ? row.probs : null;
      out.push(JSON.stringify({ id: ids[i], score: row.score, split: s.split, ...(probs ? { probs } : {}) }));
    });
  }
  writeFileAtomic(predictionsFile(dir, name), `${out.join("\n")}\n`);
  writeFileAtomic(
    path.join(dir, "predictions", `${name}.meta.json`),
    `${JSON.stringify({ readout: "expected", rows: out.length, unparsed: 0, writtenAt: new Date().toISOString() }, null, 2)}\n`,
  );
  return { rows: out.length, unparsed: 0 };
}
