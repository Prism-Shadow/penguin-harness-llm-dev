/**
 * The workbench's API: GET only, every answer JSON, every refusal `{ error: { code, message } }`.
 *
 *   GET /paths                     { runsRoot } — the one path the Agent writes runs under
 *   GET /runs                      { runsRoot, runs: RunSummary[] }, newest first
 *   GET /runs/<run>                { run: RunSummary }
 *   GET /runs/<run>/curves         RunCurves
 *   GET /runs/<run>/config         RunConfig
 *   GET /runs/<run>/results?rows=N RunResults, the first N predictions (default 20, at most 200)
 *   GET /runs/<run>/log?lines=N    RunLog, the last N lines (default 200, at most 2000)
 */
import { isRealDir, RUN_NAME } from "./safe-fs.js";
import { MAX_LOG_LINES, MAX_PREDICTION_ROWS, Runs } from "./runs.js";
import type { ApiErrorBody } from "./types.js";

export interface Request {
  method: string;
  path: string;
  query: Record<string, string>;
}

export interface Response {
  status: number;
  body: unknown;
}

const fail = (status: number, code: string, message: string): Response => ({
  status,
  body: { error: { code, message } satisfies ApiErrorBody },
});

function count(raw: string | undefined, fallback: number, max: number): number {
  const n = raw === undefined ? fallback : Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? Math.min(n, max) : fallback;
}

export function createApi(runsRoot: string, now: () => number = Date.now): { handle(req: Request): Response } {
  const runs = new Runs(runsRoot, now);
  return {
    handle(req: Request): Response {
      if (req.method !== "GET")
        return fail(405, "method_not_allowed", "This workbench only reads: it answers GET. Start, stop and change runs from a shell.");
      let segments: string[];
      try {
        segments = req.path.split("/").filter((s) => s !== "").map((s) => decodeURIComponent(s));
      } catch {
        return fail(400, "bad_path", `Not a path this workbench answers: ${req.path}`);
      }
      if (segments.length === 1 && segments[0] === "paths") return { status: 200, body: { runsRoot } };
      if (segments[0] !== "runs") return fail(404, "no_such_route", `No route ${req.path}.`);
      if (!isRealDir(runsRoot))
        return fail(409, "runs_root_unusable", `The runs root ${runsRoot} is missing or is a link; it must be a real directory.`);
      if (segments.length === 1) return { status: 200, body: { runsRoot, runs: runs.list() } };
      const run = segments[1]!;
      if (!RUN_NAME.test(run))
        return fail(400, "bad_run_name", `"${run.slice(0, 64)}" is not a run name: one folder name of letters, digits, dots, dashes and underscores.`);
      if (!runs.has(run)) return fail(404, "no_such_run", `No run ${run} under ${runsRoot}.`);
      if (segments.length === 2) return { status: 200, body: { run: runs.summary(run) } };
      if (segments.length === 3) {
        switch (segments[2]) {
          case "curves":
            return { status: 200, body: runs.curves(run) };
          case "config":
            return { status: 200, body: runs.configFile(run) };
          case "results":
            return { status: 200, body: runs.results(run, count(req.query.rows, 20, MAX_PREDICTION_ROWS)) };
          case "log":
            return { status: 200, body: runs.log(run, count(req.query.lines, 200, MAX_LOG_LINES)) };
        }
      }
      return fail(404, "no_such_route", `No route ${req.path}.`);
    },
  };
}
