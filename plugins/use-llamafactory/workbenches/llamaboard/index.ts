/**
 * The LlamaFactory workbench's handler: a small training app over one work folder.
 *
 *   <work folder>/runs/<run>/     one run each: config.yaml, running_log.txt, what LlamaFactory writes
 *   <work folder>/datasets/       the user's datasets and their dataset_info.json
 *   <work folder>/drafts/         configs the AI assists draft, shown as checklists on the launch page
 *
 * The work folder is the workbench's data folder unless the user chose another in the page's
 * settings (./lib/work-folder.ts).
 *
 * It starts runs itself when the user confirms a checklist — one the Agent drafted in the launch
 * page's conversation, a Retrain, or one the Agent showed in a chat and starts with its helper on
 * the user's word (./lib/job-runner.ts) — in Docker or with `llamafactory-cli`, detached so they
 * survive a restart — and reads every run under the runs root, the Agent's included
 * (./lib/runs.ts). The Agent is asked only for judgement: configure a run, read a failure,
 * prepare the machine, decide an RSI's next learning rate (./lib/assists.ts, ./lib/rsi.ts) — and
 * an RSI's rounds, too, are started here, on the Agent's request, from the baseline's config. The page asks this handler for everything it shows
 * (./lib/routes.ts).
 */
import os from "node:os";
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
import { StateStore } from "./lib/state.js";
import { taskLink } from "./lib/task-link.js";
import { perFolder, WorkFolder } from "./lib/work-folder.js";
import type { Places } from "./lib/work-folder.js";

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

        const exec = nodeExec();
        const store = new StateStore(host);
        // Nothing may change folders while a run or an assist is under way: they name the folder they began in.
        const folder: WorkFolder = new WorkFolder({ store, defaultRoot: dataDir, now: Date.now, log: (message) => host.log(message), busy: (): boolean => runner.busy() || assists.busy(), working: () => assists.working() });
        const places = (): Places => folder.places();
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
        const runner: JobRunner = new JobRunner({
          exec,
          machine,
          environment,
          store,
          places,
          defaultRoot: dataDir,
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
        const runsIn = perFolder((root) => new Runs(root));
        const datasetsIn = perFolder((dir) => new Datasets(dir));
        const runs = () => runsIn(places().runsRoot);
        const datasets = () => datasetsIn(places().datasetsDir);
        const assists = new Assists({
          host,
          store,
          places,
          env: () => environment.report(runner.holders()),
          datasets: () => ({ builtin: BUILTIN_DATASETS, user: datasets().list() }),
          runNames: () => new Set(runs().names()),
          now: Date.now,
          sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
          log: (message) => host.log(message),
        });
        // A run's task page in the Web App, from where the host keeps this Agent's copy of the workbench.
        // The model cache a run reads: Docker runs mount hfCache(); a CLI run reads the server's
        // HF_HOME, else Hugging Face's own default.
        const modelCache = (kind: "docker" | "cli") => (kind === "docker" ? hfCache() : (environment.hfHome() ?? path.join(os.homedir(), ".cache", "huggingface")));
        const api = createApi({ folder, runs, datasets, runner, environment, assists, link: (run) => taskLink(dataDir, run), modelCache });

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
