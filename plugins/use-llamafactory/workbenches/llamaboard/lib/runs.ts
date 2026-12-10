/**
 * The runs under the runs root, read from the files LlamaFactory writes into each output_dir:
 * the task list's summaries, a run's curves, its YAML, its results and the end of its log.
 * Nothing here writes, spawns or follows a link (./safe-fs.ts). What only the job runner knows —
 * whether a run is queued, whether its process is alive, how it was started — comes in as
 * `LiveFacts` (./job-runner.ts).
 */
import { readFlatYaml } from "./config-yaml.js";
import { classifyFailure } from "./failure.js";
import { redact } from "./redact.js";
import { runStatus } from "./run-status.js";
import { at4, GradNormCache } from "./stdout-metrics.js";
import { childDirs, readHeadLines, readJson, readRange, readTail, readText, realDir, regularFile, RUN_NAME } from "./safe-fs.js";
import type { Found } from "./safe-fs.js";
import { TrainerLogCache } from "./trainer-log.js";
import type { LogRow } from "./trainer-log.js";
import { TrainerStateCache } from "./trainer-state.js";
import type {
  CurvePoint,
  MetricValue,
  MetricsFile,
  PredictionRow,
  RunConfig,
  RunCurves,
  RunLaunch,
  RunLog,
  RunResults,
  RunSummary,
} from "./types.js";

/** What the job runner knows of a run that its files do not say. */
export interface LiveFacts {
  queued: boolean;
  /** Whether its process is alive; null when the workbench cannot tell. */
  alive: boolean | null;
  launch: RunLaunch | null;
  /** The workbench could stop it while it runs. */
  stoppable: boolean;
}

const NO_FACTS: LiveFacts = { queued: false, alive: null, launch: null, stoppable: false };

/** What LlamaFactory writes when a stage ends (`trainer.save_metrics`). */
export const RESULT_FILES = ["all_results.json", "train_results.json", "eval_results.json", "predict_results.json"] as const;
/** The run's YAML as the Skill saves it, else what LlamaBoard saves. */
export const CONFIG_FILES = ["config.yaml", "training_args.yaml"] as const;
export const PREDICTIONS_FILE = "generated_predictions.jsonl";
export const LOG_FILE = "running_log.txt";
export const TRAINER_LOG_FILE = "trainer_log.jsonl";

/** The most runs the table lists. */
export const MAX_RUNS = 500;
/** The most training points a curve answers; longer runs are thinned evenly (evaluations all kept). */
export const MAX_CURVE_POINTS = 2000;
export const MAX_PREDICTION_ROWS = 200;
export const MAX_LOG_LINES = 2000;

const KIB = 1024;
const MIB = 1024 * KIB;
const CONFIG_CAP = 256 * KIB;
const RESULTS_CAP = 1 * MIB;
const STATUS_TAIL_CAP = 32 * KIB;
const LOG_TAIL_CAP = 512 * KIB;
const PREDICTIONS_HEAD_CAP = 4 * MIB;
const PREDICTIONS_COUNT_CAP = 64 * MIB;
/** The longest prompt, prediction or label text answered, in characters. */
const CELL_CAP = 4000;

const clip = (text: string, cap = CELL_CAP) => (text.length > cap ? `${text.slice(0, cap)}…` : text);
const num = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);
/** The largest / smallest of the numbers among `values` (loops: a long array spread into Math.max overflows the stack). */
const maxOf = (values: readonly (number | null | undefined)[]): number | null => {
  let best: number | null = null;
  for (const v of values) if (typeof v === "number" && (best === null || v > best)) best = v;
  return best;
};
const minOf = (values: readonly number[]): number | null => {
  let best: number | null = null;
  for (const v of values) if (best === null || v < best) best = v;
  return best;
};

/** Terminal control sequences (cursor moves, colours) that progress bars and loggers print. */
const ANSI = /\x1b\[[0-9;?]*[ -/]*[@-~]/g;

/** What a terminal would show of a line a progress bar rewrote with carriage returns. */
function visible(line: string): string {
  const parts = line
    .replace(ANSI, "")
    .split("\r")
    .filter((part) => part.trim() !== "");
  return parts.length === 0 ? "" : parts[parts.length - 1]!;
}

export class Runs {
  private readonly logs = new TrainerLogCache();
  private readonly states = new TrainerStateCache();
  private readonly gradNorms = new GradNormCache();

  constructor(
    readonly root: string,
    private readonly now: () => number = Date.now,
  ) {}

  /** Whether `run` names a run: a valid name and a real directory under the root. */
  has(run: string): boolean {
    return RUN_NAME.test(run) && realDir(this.root, run) !== null;
  }

  /**
   * The runs, the most recently written first: at most MAX_RUNS of them, chosen by a cheap look
   * at each folder (its own mtime and its trainer log's) before any is read.
   */
  list(facts: (run: string) => LiveFacts = () => NO_FACTS): RunSummary[] {
    const recent = (name: string) => maxOf([realDir(this.root, name)?.stat.mtimeMs, this.mtime(name, TRAINER_LOG_FILE)]) ?? 0;
    return childDirs(this.root, 10 * MAX_RUNS)
      .filter((name) => RUN_NAME.test(name))
      .map((name) => ({ name, at: recent(name) }))
      .sort((a, b) => b.at - a.at)
      .slice(0, MAX_RUNS)
      .map(({ name }) => this.summary(name, facts(name)))
      .sort((a, b) => sortKey(b).localeCompare(sortKey(a)) || a.name.localeCompare(b.name));
  }

  /** The names of the run folders, without reading any of them. */
  names(): string[] {
    return childDirs(this.root, 10 * MAX_RUNS).filter((name) => RUN_NAME.test(name));
  }

  /**
   * When the run was made: its config's write time, ISO 8601; null without a config. A run deleted
   * and made again under the same name gets another one, and unlike the job record (one per run
   * name, replaced by a run of that name in another work folder) it stays with the run's folder.
   */
  createdAt(run: string): string | null {
    if (!this.has(run)) return null;
    for (const file of CONFIG_FILES) {
      const m = this.mtime(run, file);
      if (m !== null) return new Date(m).toISOString();
    }
    return null;
  }

  private config(run: string): { file: string; text: string; truncated: boolean } | null {
    for (const file of CONFIG_FILES) {
      const found = regularFile(this.root, run, file);
      if (found === null) continue;
      const got = readText(found, CONFIG_CAP);
      if (got !== null) return { file, text: got.text, truncated: got.truncated };
    }
    return null;
  }

  private mtime(run: string, ...parts: string[]): number | null {
    return regularFile(this.root, run, ...parts)?.stat.mtimeMs ?? null;
  }

  summary(run: string, facts: LiveFacts = NO_FACTS): RunSummary {
    const dir = realDir(this.root, run);
    const config = this.config(run);
    const yaml = config === null ? {} : readFlatYaml(config.text);
    const adapter = readJsonObject(this.root, run, "adapter_config.json");
    const log = this.logs.read(this.root, run);
    const state = log.rows.length === 0 ? this.states.read(this.root, run) : null;

    const last: LogRow | undefined = log.rows[log.rows.length - 1];
    const losses = log.rows.filter((r) => r.loss !== null);
    const evals = log.rows.map((r) => r.evalLoss).filter((v): v is number => v !== null);
    const stateLosses = state?.history.filter((e) => e.loss !== null) ?? [];
    const stateEvals = state?.history.map((e) => e.evalLoss).filter((v): v is number => v !== null) ?? [];

    let results: { mtimeMs: number; file: string } | null = null;
    for (const file of RESULT_FILES) {
      const m = this.mtime(run, file);
      if (m !== null && (results === null || m > results.mtimeMs)) results = { mtimeMs: m, file };
    }
    const logFile = regularFile(this.root, run, LOG_FILE);
    const logTail = logFile === null ? null : (readTail(logFile, STATUS_TAIL_CAP)?.text ?? null);
    const configMtime = config === null ? null : this.mtime(run, config.file);
    const predictionsMtime = this.mtime(run, PREDICTIONS_FILE);
    const activityMs = maxOf([log.mtimeMs, logFile?.stat.mtimeMs, configMtime, dir?.stat.mtimeMs, this.mtime(run, "trainer_state.json")]);
    const status = facts.queued
      ? { status: "queued" as const, detail: null }
      : runStatus({ now: this.now(), results, trainerLogMtimeMs: log.mtimeMs, activityMs, logTail, alive: facts.alive });

    const train = results === null || losses.length > 0 ? null : readJsonObject(this.root, run, "train_results.json");
    const evalResults = evals.length > 0 || stateEvals.length > 0 ? null : readJsonObject(this.root, run, "eval_results.json");
    const updatedMs = maxOf([activityMs, results?.mtimeMs, predictionsMtime]);
    const adapterBase = typeof adapter?.base_model_name_or_path === "string" ? adapter.base_model_name_or_path : null;
    const startedAt = facts.launch?.startedAt ?? (facts.queued ? null : configMtime === null ? null : new Date(configMtime).toISOString());
    const live = status.status === "running" || status.status === "queued";
    const failure =
      status.status === "failed" && status.detail !== null ? { kind: classifyFailure(status.detail), line: status.detail } : null;

    return {
      name: run,
      status: status.status,
      statusDetail: status.detail,
      failure,
      model: yaml.model_name_or_path ?? adapterBase,
      stage: yaml.stage ?? null,
      finetuningType: yaml.finetuning_type ?? (adapter !== null ? "lora" : null),
      dataset: yaml.dataset ?? yaml.eval_dataset ?? null,
      template: yaml.template ?? null,
      step: last?.step ?? state?.globalStep ?? null,
      totalSteps: last?.totalSteps ?? state?.maxSteps ?? null,
      percentage: last?.percentage ?? null,
      epoch: last?.epoch ?? stateLosses[stateLosses.length - 1]?.epoch ?? null,
      latestLoss: losses[losses.length - 1]?.loss ?? stateLosses[stateLosses.length - 1]?.loss ?? num(train?.train_loss),
      bestEvalLoss: minOf(evals) ?? minOf(stateEvals) ?? num(evalResults?.eval_loss),
      elapsed: last?.elapsed ?? null,
      remaining: status.status === "running" ? (last?.remaining ?? null) : null,
      startedAt,
      updatedAt: updatedMs === null ? null : new Date(updatedMs).toISOString(),
      launch: facts.launch,
      canStop: live && (facts.queued || facts.stoppable),
      canDelete: !live,
      files: {
        config: config !== null,
        trainerLog: log.mtimeMs !== null,
        results: results !== null,
        predictions: predictionsMtime !== null,
        log: logFile !== null,
      },
    };
  }

  curves(run: string): RunCurves {
    const log = this.logs.read(this.root, run);
    const state = this.states.read(this.root, run);
    const byStep = new Map<number, CurvePoint>();
    const at = (step: number): CurvePoint => {
      let point = byStep.get(step);
      if (point === undefined) {
        point = { step, epoch: null, loss: null, evalLoss: null, lr: null, gradNorm: null };
        byStep.set(step, point);
      }
      return point;
    };
    for (const row of log.rows) {
      if (row.loss === null && row.evalLoss === null) continue; // the closing summary line
      const point = at(row.step);
      if (row.loss !== null) {
        point.loss = row.loss;
        point.lr = row.lr ?? point.lr;
        point.epoch = row.epoch ?? point.epoch;
      }
      if (row.evalLoss !== null) point.evalLoss = row.evalLoss;
    }
    // The trainer state adds the gradient norm to the steps the trainer log has; a run with no
    // trainer log takes every curve from it.
    const fromState = log.rows.length === 0;
    for (const entry of state?.history ?? []) {
      const point = fromState ? at(entry.step) : byStep.get(entry.step);
      if (point === undefined) continue;
      if (entry.gradNorm !== null) point.gradNorm = entry.gradNorm;
      if (fromState) {
        if (entry.loss !== null) point.loss = entry.loss;
        if (entry.evalLoss !== null) point.evalLoss = entry.evalLoss;
        if (entry.lr !== null) point.lr = entry.lr;
        if (entry.epoch !== null) point.epoch = entry.epoch;
      }
    }
    // Steps after the newest checkpoint take their gradient norm from the Trainer's printout.
    if (!fromState && [...byStep.values()].some((p) => p.loss !== null && p.gradNorm === null)) {
      const printed = this.gradNorms.read(this.root, run);
      for (const point of byStep.values()) {
        if (point.loss === null || point.gradNorm !== null || point.epoch === null) continue;
        point.gradNorm = printed.get(`${at4(point.epoch)}|${at4(point.loss)}`) ?? null;
      }
    }
    const all = [...byStep.values()].sort((a, b) => a.step - b.step);
    const { points, downsampled } = thin(all, MAX_CURVE_POINTS);
    const lastRow = log.rows[log.rows.length - 1];
    return { run, points, totalSteps: lastRow?.totalSteps ?? state?.maxSteps ?? null, downsampled, truncated: log.truncated };
  }

  configFile(run: string): RunConfig {
    const config = this.config(run);
    return config === null
      ? { run, file: null, text: null, truncated: false }
      : { run, file: config.file, text: redact(config.text), truncated: config.truncated };
  }

  results(run: string, rows: number): RunResults {
    const metrics: MetricsFile[] = [];
    for (const file of RESULT_FILES) {
      const values = readJsonObject(this.root, run, file);
      if (values !== null) metrics.push({ file, values: flatValues(values) });
    }
    return { run, metrics, predictions: this.predictions(run, rows) };
  }

  private predictions(run: string, rows: number): RunResults["predictions"] {
    const found = regularFile(this.root, run, PREDICTIONS_FILE);
    if (found === null) return null;
    const head = readHeadLines(found, PREDICTIONS_HEAD_CAP);
    if (head === null) return null;
    const out: PredictionRow[] = [];
    for (const line of head.lines) {
      if (out.length >= rows) break;
      if (line.trim() === "") continue;
      try {
        const r = JSON.parse(line) as Record<string, unknown>;
        const text = (v: unknown) => clip(typeof v === "string" ? v : v === undefined || v === null ? "" : JSON.stringify(v));
        out.push({ prompt: text(r.prompt), predict: text(r.predict), label: text(r.label) });
      } catch {
        // a line still being written
      }
    }
    const total = head.complete
      ? head.lines.filter((line) => line.trim() !== "").length
      : found.stat.size <= PREDICTIONS_COUNT_CAP
        ? countLines(found)
        : null;
    return { file: PREDICTIONS_FILE, rows: out, total };
  }

  log(run: string, lines: number): RunLog {
    const found = regularFile(this.root, run, LOG_FILE);
    if (found === null) return { run, file: null, lines: [], size: 0, truncated: false };
    const tail = readTail(found, LOG_TAIL_CAP);
    if (tail === null) return { run, file: null, lines: [], size: 0, truncated: false };
    const all = tail.text.split("\n").map(visible);
    while (all.length > 0 && all[all.length - 1] === "") all.pop();
    const shown = all.slice(-lines).map((line) => redact(clip(line, 2000)));
    return { run, file: LOG_FILE, lines: shown, size: tail.size, truncated: tail.truncated || all.length > lines };
  }
}

/**
 * Newest first by when a run began — queued, started, or its config written — never by its last
 * write, so two runs training side by side keep their places in the list.
 */
function sortKey(run: RunSummary): string {
  return run.launch?.queuedAt ?? run.startedAt ?? run.updatedAt ?? "";
}

function readJsonObject(root: string, run: string, file: string): Record<string, unknown> | null {
  const found = regularFile(root, run, file);
  if (found === null) return null;
  const value = readJson(found, RESULTS_CAP);
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
}

function flatValues(values: Record<string, unknown>): Record<string, MetricValue> {
  const out: Record<string, MetricValue> = {};
  for (const [key, value] of Object.entries(values)) {
    if (value === null || typeof value === "number" || typeof value === "boolean") out[key] = value;
    else if (typeof value === "string") out[key] = clip(value, 500);
    else out[key] = clip(JSON.stringify(value), 500);
  }
  return out;
}

/** Every evaluation point and the last point, plus training points evenly thinned to `cap`. */
function thin(points: CurvePoint[], cap: number): { points: CurvePoint[]; downsampled: boolean } {
  const training = points.filter((p) => p.loss !== null).length;
  if (training <= cap) return { points, downsampled: false };
  const stride = Math.ceil(training / cap);
  let i = 0;
  const kept = points.filter((p, index) => {
    if (p.loss === null) return true;
    const keep = i % stride === 0 || p.evalLoss !== null || index === points.length - 1;
    i++;
    return keep;
  });
  return { points: kept, downsampled: true };
}

/** The lines of a file (a last line without a newline counted), read a megabyte at a time. */
function countLines(file: Found): number | null {
  const size = file.stat.size;
  let lines = 0;
  let lastByte = 10;
  for (let offset = 0; offset < size; ) {
    const got = readRange(file, offset, MIB);
    if (got === null) return null;
    if (got.buf.length === 0) break;
    for (const byte of got.buf) if (byte === 10) lines++;
    lastByte = got.buf[got.buf.length - 1]!;
    offset += got.buf.length;
  }
  return lastByte === 10 ? lines : lines + 1;
}
