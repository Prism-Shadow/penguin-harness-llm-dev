/**
 * The pipeline CLI (`router-lab <command>`, the Python package in the plugin's `pipeline/`):
 * the argument lists the jobs run it with, and the JSON-lines events it writes to stdout —
 * `progress` while working, `log` as needed, then exactly one `done` or `error`.
 */
import fs from "node:fs";
import { isFile } from "./files.js";

export interface PipelineEvent {
  event: "progress" | "log" | "done" | "error" | string;
  message?: string;
  [key: string]: unknown;
}

export interface EventSummary {
  /** The last progress event, as written. */
  progress: PipelineEvent | null;
  /** The last few log messages. */
  logs: string[];
  /** The final event, when there is one. */
  done: PipelineEvent | null;
  error: PipelineEvent | null;
  /** The latest spend any event reported (`spent_cny`, `spend_cny` or `cost_cny`). */
  spentCny: number | null;
}

const SPEND_KEYS = ["spent_cny", "spend_cny", "spent", "cost_cny", "total_cost_cny"] as const;

function spendOf(event: PipelineEvent): number | null {
  for (const key of SPEND_KEYS) {
    const value = event[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

/** Folds an events file into what a status needs. Lines that are not JSON are ignored. */
export function summarizeEvents(text: string): EventSummary {
  const summary: EventSummary = { progress: null, logs: [], done: null, error: null, spentCny: null };
  for (const line of text.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed.startsWith("{")) continue;
    let event: PipelineEvent;
    try {
      event = JSON.parse(trimmed) as PipelineEvent;
    } catch {
      continue;
    }
    if (typeof event !== "object" || event === null || typeof event.event !== "string") continue;
    const spent = spendOf(event);
    if (spent !== null) summary.spentCny = spent;
    if (event.event === "progress") summary.progress = event;
    else if (event.event === "log" && typeof event.message === "string") {
      summary.logs.push(event.message);
      if (summary.logs.length > 20) summary.logs.shift();
    } else if (event.event === "done") summary.done = event;
    else if (event.event === "error") summary.error = event;
  }
  return summary;
}

/** Summaries cached by file and size, so a page polling a long `answer` run rereads nothing. */
const cache = new Map<string, { size: number; summary: EventSummary }>();

export function readEvents(file: string): EventSummary {
  if (!isFile(file)) return summarizeEvents("");
  const size = fs.statSync(file).size;
  const hit = cache.get(file);
  if (hit && hit.size === size) return hit.summary;
  const summary = summarizeEvents(fs.readFileSync(file, "utf8"));
  cache.set(file, { size, summary });
  return summary;
}

export interface CollectArgs {
  size: number;
  seed: number;
  mix?: Record<string, number>;
}

/** A provider the tiers call: its key file (a path, never the key) and its base URL. */
export interface Upstream {
  provider: string;
  keyFile: string;
  baseUrl: string;
}

/** `--key-file PROVIDER=PATH --base-url PROVIDER=URL` for each provider. */
function upstreamArgv(providers: readonly Upstream[]): string[] {
  return providers.flatMap((p) => ["--key-file", `${p.provider}=${p.keyFile}`, "--base-url", `${p.provider}=${p.baseUrl}`]);
}

export interface AnswerArgs {
  budgetCny: number;
  concurrency: number;
  redoTruncated: boolean;
  providers: readonly Upstream[];
  plan: string;
  maxTokens?: number;
  limit?: number;
}

export interface LabelArgs {
  valFrac: number;
  testSize: number;
  seed: number;
}

export interface EvaluateArgs {
  predictions: string;
  out: string;
  threshold?: number;
  tuneOnVal: boolean;
  /** With tuneOnVal: the accuracy below always-strong the tuned threshold may give up (0.01 = 1 point). */
  maxAccDrop?: number;
}

export interface ServeArgs {
  port: number;
  routerUrl: string;
  threshold: number;
  providers: readonly Upstream[];
  /** The tiers as `provider/model@effort` specs. */
  cheap: string;
  strong: string;
  /** The labels' strong-to-cheap cost ratio, for what a cheap answer would have cost at the strong tier. */
  strongCostRatio?: number;
}

/** `router-lab collect …` */
export function collectArgv(run: string, a: CollectArgs): string[] {
  const argv = ["collect", "--run", run, "--size", String(a.size), "--seed", String(a.seed)];
  if (a.mix && Object.keys(a.mix).length > 0) argv.push("--mix", JSON.stringify(a.mix));
  return argv;
}

/** `router-lab answer …` — a key goes by its file's path, never by value. */
export function answerArgv(run: string, a: AnswerArgs): string[] {
  const argv = [
    "answer",
    "--run",
    run,
    ...upstreamArgv(a.providers),
    "--budget-cny",
    String(a.budgetCny),
    "--concurrency",
    String(a.concurrency),
  ];
  argv.push("--plan", a.plan);
  if (a.maxTokens !== undefined) argv.push("--max-tokens", String(a.maxTokens));
  if (a.redoTruncated) argv.push("--redo-truncated");
  if (a.limit !== undefined) argv.push("--limit", String(a.limit));
  return argv;
}

export function labelArgv(run: string, a: LabelArgs): string[] {
  return [
    "label",
    "--run",
    run,
    "--val-frac",
    String(a.valFrac),
    "--test-size",
    String(a.testSize),
    "--seed",
    String(a.seed),
  ];
}

export function evaluateArgv(run: string, a: EvaluateArgs): string[] {
  const argv = ["evaluate", "--run", run, "--predictions", a.predictions];
  if (a.tuneOnVal) argv.push("--tune-on", "val", "--max-acc-drop", String(a.maxAccDrop ?? 0));
  else argv.push("--threshold", String(a.threshold ?? 0.5));
  argv.push("--out", a.out);
  return argv;
}

export function serveArgv(a: ServeArgs): string[] {
  return [
    "serve",
    "--port",
    String(a.port),
    "--router-url",
    a.routerUrl,
    ...upstreamArgv(a.providers),
    "--threshold",
    String(a.threshold),
    "--cheap-model",
    a.cheap,
    "--strong-model",
    a.strong,
    ...(a.strongCostRatio !== undefined ? ["--strong-cost-ratio", String(a.strongCostRatio)] : []),
  ];
}
