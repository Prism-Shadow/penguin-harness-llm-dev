/**
 * Router Lab's handler: the JSON API (lib/routes.ts) over the job runner (lib/jobs.ts), with
 * the state in host state and every file — run directories, job logs — in the workbench's
 * agent-level data folder. `create` runs on every load; it reconciles the jobs it finds in
 * state, which is how a reload re-attaches to containers and processes still running.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { WorkbenchPackage, WorkbenchResponse } from "@prismshadow/penguin-server/plugin";
import type { Fetch } from "./lib/deploy.js";
import type { Exec } from "./lib/exec.js";
import { nodeExec } from "./lib/exec.js";
import { readEvents } from "./lib/pipeline.js";
import { JobRunner } from "./lib/jobs.js";
import type { JobFiles } from "./lib/jobs.js";
import { locatePackage } from "./lib/locate.js";
import type { Ctx } from "./lib/routes.js";
import { handle } from "./lib/routes.js";
import { convertPredictions, convertScores, runDir } from "./lib/runs.js";
import { defaultSettings, effectiveSettings } from "./lib/settings.js";
import { Store } from "./lib/state.js";
import type { StateHost } from "./lib/state.js";
import type { Env, Readout } from "./lib/steps.js";
import { readoutName } from "./lib/steps.js";
import type { Job, Settings } from "./lib/types.js";

/** Finds an executable on PATH, then in ~/.local/bin (where uv's installer puts it). */
function findExecutable(name: string): string | null {
  const dirs = [...(process.env.PATH ?? "").split(":"), path.join(os.homedir(), ".local", "bin")];
  for (const dir of dirs) {
    if (dir === "") continue;
    const file = path.join(dir, name);
    try {
      fs.accessSync(file, fs.constants.X_OK);
      if (fs.statSync(file).isFile()) return file;
    } catch {
      // not here
    }
  }
  return null;
}

export interface Deps {
  host: StateHost & { log(message: string): void };
  dataDir: string;
  /** Shared by every copy of the app on this server when installed from a plugin: the venv, the HF cache. */
  cacheDir: string;
  workbenchDir: string;
  exec?: Exec;
  fetch?: Fetch;
  uid?: number;
  gid?: number;
  /** The Docker CLI detached jobs run; `docker` on PATH. */
  dockerCommand?: string;
}

/** Everything the routes need, built once per load. Tests call this with fakes. */
export function makeContext(deps: Deps): Ctx {
  const store = new Store(deps.host);
  const exec = deps.exec ?? nodeExec;
  const defaults = defaultSettings({ dataDir: deps.dataDir, cacheDir: deps.cacheDir });
  const settingsNow = (): Settings => effectiveSettings(store.read().settings, defaults);
  const runner = new JobRunner({
    exec,
    store,
    dataDir: deps.dataDir,
    log: (message) => deps.host.log(message),
    onSuccess: {
      predict: (job: Job, files: JobFiles) => {
        const a = job.args as { checkpoint: string; mode?: Readout; target?: string; valFile: string; testFile: string };
        const dir = runDir(settingsNow(), job.run);
        const mode = a.mode ?? "expected";
        const result =
          mode === "expected"
            ? convertScores(dir, a.checkpoint, [
                { split: "val", file: a.valFile, scores: path.join(files.dir, "val", "scores.jsonl") },
                { split: "test", file: a.testFile, scores: path.join(files.dir, "test", "scores.jsonl") },
              ])
            : convertPredictions(dir, readoutName(a.checkpoint, "generate"), [
                { split: "val", file: a.valFile, generated: path.join(files.dir, "val", "generated_predictions.jsonl") },
                { split: "test", file: a.testFile, generated: path.join(files.dir, "test", "generated_predictions.jsonl") },
              ], a.target === "count" ? 1 / 3 : 1);
        deps.host.log(`router-lab: ${a.checkpoint} (${mode}): ${result.rows} predictions, ${result.unparsed} unparsed`);
        return null;
      },
    },
    onEnd: {
      // What a replay spent through the gateway counts against the live-test budget.
      replay: async (_job, files) => {
        const events = readEvents(files.events);
        // The final event carries the totals; an abort leaves only the last progress.
        const last = [events.done, events.error, events.progress].find((e) => typeof e?.spent_cny === "number") ?? null;
        const spent = typeof last?.spent_cny === "number" ? last.spent_cny : 0;
        const ifStrong = typeof last?.if_strong_cny === "number" ? last.if_strong_cny : 0;
        const requests = typeof last?.requests === "number" ? last.requests : 0;
        await store.update((s) => {
          s.live.spentCny += spent;
          s.live.ifStrongCny += ifStrong;
          s.live.requests += requests;
        });
      },
    },
  });
  const uid = deps.uid ?? process.getuid?.() ?? 1000;
  const gid = deps.gid ?? process.getgid?.() ?? 1000;
  const fetcher: Fetch = deps.fetch ?? ((url, init) => fetch(url, init));
  return {
    store,
    runner,
    exec,
    fetch: fetcher,
    defaults,
    env(settings: Settings): Env {
      return {
        settings,
        packageDir: locatePackage(deps.workbenchDir, settings.packageDir),
        uv: settings.uvPath !== "" ? settings.uvPath : findExecutable("uv"),
        cacheDir: deps.cacheDir,
        uid,
        gid,
        docker: deps.dockerCommand ?? "docker",
      };
    },
  };
}

export default {
  modules: {
    Workbench: {
      create({ use }) {
        const host = use.host;
        const agentDirs = host.dataPaths();
        // The venv and the HF cache are the same for every copy of the app on this server;
        // a workbench made in place has no shared level and keeps them in its own cache.
        let cacheDir = agentDirs.cacheDir;
        try {
          cacheDir = host.dataPaths("server").cacheDir;
        } catch {
          // made in place: agent level only
        }
        // The emitted entry sits at <workbench>/.build/<revision>/index.js.
        const workbenchDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
        const ctx = makeContext({ host, dataDir: agentDirs.dataDir, cacheDir, workbenchDir });
        // Re-attach: settle what finished while nobody was looking; running jobs stay running.
        void ctx.runner.reconcile().catch((error: unknown) => host.log(`router-lab: reconcile failed: ${String(error)}`));
        return {
          api: {
            main: {
              async handle(req): Promise<WorkbenchResponse> {
                const res = await handle(ctx, { method: req.method, path: req.path, query: req.query, body: req.body });
                return { status: res.status ?? 200, body: res.body ?? null };
              },
            },
          },
        };
      },
    },
  },
} satisfies WorkbenchPackage;
