/**
 * The LlamaFactory workbench's handler: a small training app over the workbench's own folders.
 *
 *   <dataDir>/runs/<run>/     one run each: config.yaml, running_log.txt, what LlamaFactory writes
 *   <dataDir>/datasets/       the user's datasets and their dataset_info.json
 *   <dataDir>/drafts/         configs the AI assists write for the launch form
 *
 * It starts runs itself when the user clicks Start (./lib/job-runner.ts) — in Docker or with
 * `llamafactory-cli`, detached so they survive a restart — and reads every run under the runs
 * root, the Agent's included (./lib/runs.ts). The Agent is asked only for judgement: configure a
 * run, read a failure, prepare the machine (./lib/assists.ts). The page asks this handler for
 * everything it shows (./lib/routes.ts).
 */
import path from "node:path";
import type { WorkbenchPackage, WorkbenchResponse } from "@prismshadow/penguin-server/plugin";
import { Assists } from "./lib/assists.js";
import { BUILTIN_DATASETS, Datasets } from "./lib/datasets.js";
import { Environment } from "./lib/environment.js";
import { nodeExec } from "./lib/exec.js";
import { JobRunner } from "./lib/job-runner.js";
import { Machine } from "./lib/machine.js";
import { createApi } from "./lib/routes.js";
import { Runs } from "./lib/runs.js";
import { ensureDir } from "./lib/safe-write.js";
import { StateStore } from "./lib/state.js";

/** Whether a URL answers at all (any HTTP status) within a few seconds. */
async function probeUrl(url: string): Promise<boolean> {
  try {
    await fetch(url, { method: "HEAD", signal: AbortSignal.timeout(4000), redirect: "manual" });
    return true;
  } catch {
    return false;
  }
}

export default {
  modules: {
    Workbench: {
      create({ use, effect }) {
        const host = use.host;
        const { dataDir, cacheDir } = host.dataPaths();
        const runsRoot = path.join(dataDir, "runs");
        const datasetsDir = path.join(dataDir, "datasets");
        const draftsDir = path.join(dataDir, "drafts");
        for (const dir of [runsRoot, datasetsDir, draftsDir]) ensureDir(dir);

        const exec = nodeExec();
        const store = new StateStore(host);
        const machine = new Machine(exec);
        const env = process.env;
        const environment = new Environment({ exec, machine, store, env, now: Date.now, probeUrl });
        // Docker runs share one model cache per computer: the server's HF_HOME when it has one,
        // else the plugin's machine-level folder (a workbench made in place has none: its cache).
        const hfCache = () => {
          const own = environment.hfHome();
          if (own !== null) return own;
          try {
            return path.join(host.dataPaths("machine").dataDir, "hf");
          } catch {
            return path.join(cacheDir, "hf");
          }
        };
        const timers = new Set<ReturnType<typeof setTimeout>>();
        const runner = new JobRunner({
          exec,
          machine,
          environment,
          store,
          runsRoot,
          datasetsDir,
          hfCache,
          env,
          user: typeof process.getuid === "function" && typeof process.getgid === "function" ? { uid: process.getuid(), gid: process.getgid() } : null,
          now: Date.now,
          log: (message) => host.log(message),
          setTimer: (fn, ms) => {
            const t = setTimeout(() => {
              timers.delete(t);
              fn();
            }, ms);
            timers.add(t);
            return () => {
              clearTimeout(t);
              timers.delete(t);
            };
          },
          sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
        });
        const runs = new Runs(runsRoot);
        const datasets = new Datasets(datasetsDir);
        const assists = new Assists({
          host,
          store,
          places: { runsRoot, datasetsDir, draftsDir },
          env: () => environment.report(runner.holders()),
          datasets: () => ({ builtin: BUILTIN_DATASETS, user: datasets.list() }),
          runNames: () => new Set(runs.names()),
          now: Date.now,
          sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
          log: (message) => host.log(message),
        });
        const api = createApi({ runsRoot, datasetsDir, runs, runner, environment, datasets, assists });

        // A load (and a server restart) picks up where the last one left off: running jobs are
        // checked against their containers and processes, the queue advances, assists resume.
        assists.resume();
        void runner.reconcile();
        effect(() => {
          runner.dispose();
          assists.dispose();
          for (const t of timers) clearTimeout(t);
          timers.clear();
        });

        return {
          api: {
            main: {
              async handle(req): Promise<WorkbenchResponse> {
                const res = await api.handle({ method: req.method, path: req.path, query: req.query, body: req.body, bytes: req.bytes });
                return { status: res.status, body: res.body };
              },
            },
          },
        };
      },
    },
  },
} satisfies WorkbenchPackage;
