/**
 * The workbench's handler as the page and the Skill's helper call it, assembled the way its
 * index.ts does — over a temp data folder (the default work folder) and a temp home folder, with
 * one fake per boundary: the computer (./fake-machine.ts), the host (./fake-host.ts), a clock and
 * timers the test moves.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach } from "vitest";
import { Assists } from "../workbenches/llamaboard/lib/assists.js";
import { BUILTIN_DATASETS, Datasets } from "../workbenches/llamaboard/lib/datasets.js";
import { Environment } from "../workbenches/llamaboard/lib/environment.js";
import { JobRunner } from "../workbenches/llamaboard/lib/job-runner.js";
import { Machine } from "../workbenches/llamaboard/lib/machine.js";
import { createApi } from "../workbenches/llamaboard/lib/routes.js";
import { Runs } from "../workbenches/llamaboard/lib/runs.js";
import { StateStore } from "../workbenches/llamaboard/lib/state.js";
import { taskLink } from "../workbenches/llamaboard/lib/task-link.js";
import { perFolder, WorkFolder } from "../workbenches/llamaboard/lib/work-folder.js";
import { FakeHost } from "./fake-host.js";
import { FakeMachine } from "./fake-machine.js";

const made: string[] = [];
const disposers: (() => void)[] = [];
afterEach(() => {
  for (const d of disposers.splice(0)) d();
  for (const dir of made.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

export function tempDir(prefix = "lf-"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  made.push(dir);
  return dir;
}

/** A trainer_log.jsonl line as LlamaFactory's LogCallback writes it. */
export function logLine(step: number, total: number, fields: { loss?: number; eval_loss?: number; lr?: number; epoch?: number } = {}): string {
  return JSON.stringify({
    current_steps: step,
    total_steps: total,
    ...fields,
    percentage: Math.round((step / total) * 10000) / 100,
    elapsed_time: "0:00:10",
    remaining_time: "0:01:30",
  });
}

export const NOW = Date.parse("2026-12-03T12:00:00Z");

export interface Reply {
  status: number;
  body: any;
}

/** A form YAML a run starts from: LoRA SFT of Qwen3.5-0.8B on a built-in demo dataset. */
export const FORM_YAML = [
  "### model",
  "model_name_or_path: Qwen/Qwen3.5-0.8B",
  "template: qwen3_5",
  "enable_thinking: false",
  "",
  "### method",
  "stage: sft",
  "do_train: true",
  "finetuning_type: lora",
  "lora_rank: 16",
  "",
  "### dataset",
  "dataset_dir: <builtin>",
  "dataset: alpaca_en_demo",
  "max_samples: 200",
  "",
  "### train",
  "max_steps: 30",
  "learning_rate: 1.0e-4",
  "",
].join("\n");

export class Studio {
  readonly dataDir: string;
  /** The home folder the work folder rules see: a temp folder. */
  readonly home: string;
  /** The default work folder's runs, datasets and drafts folders. */
  readonly runsRoot: string;
  readonly datasetsDir: string;
  readonly draftsDir: string;
  readonly machine: FakeMachine;
  readonly host: FakeHost;
  readonly env: NodeJS.ProcessEnv;
  private clock = NOW;
  private timers: { at: number; fn: () => void }[] = [];
  runner!: JobRunner;
  environment!: Environment;
  api!: ReturnType<typeof createApi>;
  assists!: Assists;
  folder!: WorkFolder;

  constructor(o: { machine?: FakeMachine; host?: FakeHost; env?: NodeJS.ProcessEnv; dataDir?: string; home?: string } = {}) {
    this.home = o.home ?? tempDir("lf-home-");
    this.dataDir = o.dataDir ?? path.join(this.home, ".penguin", "llamaboard");
    this.runsRoot = path.join(this.dataDir, "runs");
    this.datasetsDir = path.join(this.dataDir, "datasets");
    this.draftsDir = path.join(this.dataDir, "drafts");
    for (const d of [this.runsRoot, this.datasetsDir, this.draftsDir]) fs.mkdirSync(d, { recursive: true });
    this.machine = o.machine ?? new FakeMachine();
    this.host = o.host ?? new FakeHost();
    this.env = o.env ?? { HF_HOME: path.join(this.dataDir, "hf") };
    this.boot();
  }

  /** (Re)assembles the handler over the same folders and state: a reload, or a server restart. */
  boot(): this {
    this.runner?.dispose();
    this.assists?.dispose();
    const now = () => this.clock;
    const store = new StateStore(this.host);
    const machine = new Machine(this.machine, now, this.env);
    this.folder = new WorkFolder({ store, defaultRoot: this.dataDir, home: this.home, now, log: (m) => this.host.log(m), busy: () => this.runner.busy() || this.assists.busy(), working: () => this.assists.working() });
    const places = () => this.folder.places();
    this.environment = new Environment({ exec: this.machine, machine, store, env: this.env, now, probeUrl: async () => true });
    this.runner = new JobRunner({
      exec: this.machine,
      machine,
      environment: this.environment,
      store,
      places,
      defaultRoot: this.dataDir,
      hfCache: () => this.environment.hfHome() ?? path.join(this.dataDir, "machine", "hf"),
      env: this.env,
      user: { uid: 1002, gid: 1002 },
      now,
      log: (m) => this.host.log(m),
      setTimer: (fn, ms) => {
        const t = { at: this.clock + ms, fn };
        this.timers.push(t);
        return () => {
          this.timers = this.timers.filter((x) => x !== t);
        };
      },
      sleep: async () => undefined,
    });
    const runsIn = perFolder((root) => new Runs(root, now));
    const datasetsIn = perFolder((dir) => new Datasets(dir));
    const runs = () => runsIn(places().runsRoot);
    const datasets = () => datasetsIn(places().datasetsDir);
    this.assists = new Assists({
      host: this.host,
      store,
      places,
      env: () => this.environment.report(this.runner.holders()),
      datasets: () => ({ builtin: BUILTIN_DATASETS, user: datasets().list() }),
      runNames: () => new Set(runs().names()),
      now,
      sleep: async () => undefined,
      log: (m) => this.host.log(m),
    });
    this.api = createApi({ folder: this.folder, runs, datasets, runner: this.runner, environment: this.environment, assists: this.assists, link: (run) => taskLink(this.dataDir, run) });
    this.assists.resume();
    const runner = this.runner;
    const assists = this.assists;
    disposers.push(() => {
      runner.dispose();
      assists.dispose();
    });
    return this;
  }

  /** Lets the image probes finish, so the environment knows which image runs on these GPUs. */
  async ready(): Promise<this> {
    await this.environment.choose();
    await this.environment.settled();
    return this;
  }

  /** Moves the clock to `ms` after NOW and runs the timers that came due. */
  async at(ms: number): Promise<this> {
    this.clock = NOW + ms;
    const due = this.timers.filter((t) => t.at <= this.clock);
    this.timers = this.timers.filter((t) => t.at > this.clock);
    for (const t of due) t.fn();
    await this.runner.reconcile();
    return this;
  }

  pendingTimers(): number {
    return this.timers.length;
  }

  dir(run: string): string {
    const dir = path.join(this.runsRoot, run);
    fs.mkdirSync(dir, { recursive: true });
    return dir;
  }

  /** Writes `<run>/<file>` and stamps it as written `ageMs` before the clock. */
  write(run: string, file: string, content: string, ageMs = 0): string {
    const full = path.join(this.dir(run), file);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, content);
    this.age(run, file, ageMs);
    return full;
  }

  append(run: string, file: string, content: string, ageMs = 0): void {
    fs.appendFileSync(path.join(this.dir(run), file), content);
    this.age(run, file, ageMs);
  }

  age(run: string, file: string, ageMs: number): void {
    const t = new Date(this.clock - ageMs);
    fs.utimesSync(path.join(this.runsRoot, run, file), t, t);
    fs.utimesSync(path.join(this.runsRoot, run), t, t);
  }

  read(run: string, file: string): string {
    return fs.readFileSync(path.join(this.runsRoot, run, file), "utf8");
  }

  async call(method: string, route: string, o: { query?: Record<string, string>; body?: unknown; bytes?: Uint8Array } = {}): Promise<Reply> {
    return (await this.api.handle({ method, path: route, query: o.query ?? {}, body: o.body, bytes: o.bytes })) as Reply;
  }

  get(route: string, query: Record<string, string> = {}): Promise<Reply> {
    return this.call("GET", route, { query });
  }

  post(route: string, body: unknown = {}): Promise<Reply> {
    return this.call("POST", route, { body });
  }

  put(route: string, body: unknown = {}): Promise<Reply> {
    return this.call("PUT", route, { body });
  }

  /** Starts a run from the launch form. */
  launch(name: string, gpus: number[] = [0], yaml = FORM_YAML): Promise<Reply> {
    return this.post("/runs", { name, yaml, gpus });
  }

  async run(name: string): Promise<any> {
    return (await this.get(`/runs/${name}`)).body.run;
  }
}
