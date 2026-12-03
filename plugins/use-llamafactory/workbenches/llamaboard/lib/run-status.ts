/**
 * Whether a run is running, done, failed or stopped, worked out from its files alone: the
 * workbench starts nothing, so it has no process to ask.
 *
 * In order:
 * 1. An exit marker — the line `llamafactory-cli exited with status N` that the Skill's launch
 *    command appends to running_log.txt — settles it: 0 is done, anything else failed.
 * 2. A results file (all_results.json, train_results.json, eval_results.json,
 *    predict_results.json) at least as new as the trainer log, once the run has been quiet for a
 *    moment, means LlamaFactory finished: it writes train_results.json and then still saves the
 *    state, runs the final evaluation and any prediction. An older results file belongs to an
 *    earlier run in the same folder and is ignored.
 * 3. An error at the end of the log (a traceback, CUDA out of memory, `Killed`) once the run
 *    has been quiet for a moment means it failed.
 * 4. Otherwise it is running while something was written within STALL_MS, and stopped after.
 */
import type { RunStatus } from "./types.js";

/** Quiet this long with no results and no error: the process is gone. */
export const STALL_MS = 10 * 60 * 1000;
/** An error line or a results file counts once the run has been quiet this long (a crash or the end stops all writes). */
export const ERROR_QUIET_MS = 30 * 1000;
/** Results written within this much before the trainer log's last line still count as this run's. */
const RESULTS_SLACK_MS = 2000;

export const EXIT_MARKER = /llamafactory-cli exited with status (\d+)/g;

/**
 * Lines that end a crashed run; the first group is what the page shows. A torchrun worker's
 * lines carry a `[rankN]: ` prefix.
 */
const RANK = String.raw`(?:\[rank\d+\]:\s*)?`;
const ERROR_LINES: readonly RegExp[] = [
  new RegExp(String.raw`^${RANK}(.*CUDA out of memory.*)$`),
  new RegExp(String.raw`^${RANK}((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception): .*)$`),
  /^(docker: Error .*)$/,
  /^(.*\bKilled)\s*$/,
];

export interface StatusFacts {
  now: number;
  /** The newest results file's mtime, and its name. */
  results: { mtimeMs: number; file: string } | null;
  trainerLogMtimeMs: number | null;
  /** The newest mtime among every file the run is known to write. */
  activityMs: number | null;
  /** The end of running_log.txt, when there is one. */
  logTail: string | null;
}

export interface Status {
  status: RunStatus;
  detail: string | null;
}

const clip = (text: string) => (text.length > 300 ? `${text.slice(0, 297)}...` : text);

/** The last error line in a log's tail, or null. */
export function lastError(tail: string): string | null {
  const lines = tail.split(/\r?\n/).slice(-400);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!.trimEnd();
    if (line === "") continue;
    for (const pattern of ERROR_LINES) {
      const m = pattern.exec(line);
      if (m) return clip(m[1]!.trim());
    }
  }
  return lines.some((line) => line.startsWith("Traceback (most recent call last)")) ? "Traceback (most recent call last)" : null;
}

function exitCode(tail: string): number | null {
  let code: number | null = null;
  for (const m of tail.matchAll(EXIT_MARKER)) code = Number(m[1]);
  return code;
}

export function runStatus(f: StatusFacts): Status {
  const code = f.logTail === null ? null : exitCode(f.logTail);
  if (code !== null) {
    if (code === 0) return { status: "done", detail: "llamafactory-cli exited with status 0" };
    const error = f.logTail === null ? null : lastError(f.logTail);
    return { status: "failed", detail: error ?? `llamafactory-cli exited with status ${code}` };
  }
  const quietMs = f.activityMs === null ? Number.POSITIVE_INFINITY : f.now - f.activityMs;
  const current = f.results !== null && (f.trainerLogMtimeMs === null || f.results.mtimeMs >= f.trainerLogMtimeMs - RESULTS_SLACK_MS);
  if (current && quietMs >= ERROR_QUIET_MS) return { status: "done", detail: f.results!.file };
  const error = f.logTail === null ? null : lastError(f.logTail);
  if (error !== null && quietMs >= ERROR_QUIET_MS) return { status: "failed", detail: error };
  if (quietMs < STALL_MS) return { status: "running", detail: null };
  return { status: "stopped", detail: null };
}
