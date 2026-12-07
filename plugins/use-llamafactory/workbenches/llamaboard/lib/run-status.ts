/**
 * Whether a run is running, done, failed or stopped, worked out from its files — and, when the
 * workbench knows it, from whether its process is alive.
 *
 * In order:
 * 1. A stop marker — the line the workbench appends when it stops a run — means stopped.
 * 2. An exit marker — `llamafactory-cli exited with status N`, which every launch (the
 *    workbench's and the Skill's) appends to running_log.txt — settles it: 0 is done, anything
 *    else failed.
 * 3. A process known to be alive is running, however quiet it is (a long download).
 * 4. A results file (all_results.json, train_results.json, eval_results.json,
 *    predict_results.json) at least as new as the trainer log means LlamaFactory finished, once
 *    the run has been quiet for a moment (it writes train_results.json and then still saves the
 *    state, runs the final evaluation and any prediction) or its process is known to be gone. An
 *    older results file belongs to an earlier run in the same folder and is ignored.
 * 5. An error at the end of the log (a traceback, CUDA out of memory, `Killed`) means it failed,
 *    on the same condition.
 * 6. A process known to be gone with neither is stopped. With no process to ask (a run the
 *    workbench did not start and cannot see), the run is running while something was written
 *    within STALL_MS, and stopped after.
 */
import type { RunStatus } from "./types.js";

/** Quiet this long with no results and no error: the process is gone. */
export const STALL_MS = 10 * 60 * 1000;
/** An error line or a results file counts once the run has been quiet this long (a crash or the end stops all writes). */
export const ERROR_QUIET_MS = 30 * 1000;
/** Results written within this much before the trainer log's last line still count as this run's. */
const RESULTS_SLACK_MS = 2000;

export const EXIT_MARKER = /llamafactory-cli exited with status (\d+)/g;
/** What the workbench appends to running_log.txt when it stops a run. */
export const STOP_MARKER_LINE = "llamafactory-cli was stopped from the LlamaFactory workbench";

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
  /** Whether the run's process is alive: true or false when the workbench can tell, null when it cannot. */
  alive?: boolean | null;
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

/** The last marker in the tail: an exit status, or `stopped`. */
function lastMarker(tail: string): number | "stopped" | null {
  let marker: number | "stopped" | null = null;
  let at = -1;
  for (const m of tail.matchAll(EXIT_MARKER)) {
    if ((m.index ?? 0) > at) {
      at = m.index ?? 0;
      marker = Number(m[1]);
    }
  }
  const stop = tail.lastIndexOf(STOP_MARKER_LINE);
  if (stop > at) marker = "stopped";
  return marker;
}

export function runStatus(f: StatusFacts): Status {
  const marker = f.logTail === null ? null : lastMarker(f.logTail);
  if (marker === "stopped") return { status: "stopped", detail: null };
  if (marker !== null) {
    if (marker === 0) return { status: "done", detail: "llamafactory-cli exited with status 0" };
    const error = f.logTail === null ? null : lastError(f.logTail);
    return { status: "failed", detail: error ?? `llamafactory-cli exited with status ${marker}` };
  }
  if (f.alive === true) return { status: "running", detail: null };
  const gone = f.alive === false;
  const quietMs = f.activityMs === null ? Number.POSITIVE_INFINITY : f.now - f.activityMs;
  const settled = gone || quietMs >= ERROR_QUIET_MS;
  const current = f.results !== null && (f.trainerLogMtimeMs === null || f.results.mtimeMs >= f.trainerLogMtimeMs - RESULTS_SLACK_MS);
  if (current && settled) return { status: "done", detail: f.results!.file };
  const error = f.logTail === null ? null : lastError(f.logTail);
  if (error !== null && settled) return { status: "failed", detail: error };
  if (gone) return { status: "stopped", detail: null };
  if (quietMs < STALL_MS) return { status: "running", detail: null };
  return { status: "stopped", detail: null };
}
