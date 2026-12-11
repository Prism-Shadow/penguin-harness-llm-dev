/**
 * The job runner: starts the runs the launch form asks for, queues a run whose GPUs are busy,
 * stops runs, and keeps all of it right across reloads and server restarts.
 *
 * - **Start.** A run gets its folder and its checked `config.yaml` (./config-check.ts), joins
 *   the queue, and starts as soon as every GPU it asked for is free: in Docker as a detached
 *   container (`docker run -d`, labelled with the run's folder), or with `llamafactory-cli` as a
 *   detached process group whose pid is kept. Either way the run outlives the server.
 * - **Queue.** A GPU is busy while a run of this workbench holds it or any process computes on
 *   it. Queued runs start in order, each as soon as its GPUs are free; a run waiting for a GPU
 *   keeps the runs behind it off that GPU, so a run needing two GPUs is never starved by runs
 *   needing one. The queue lives in the workbench's state and advances on a timer while it is
 *   not empty, and on every reconcile.
 * - **Reconcile.** On load and on every list request, each running job is checked against its
 *   container or process; one that is gone has ended, and its files say how (./run-status.ts).
 * - **Stop.** `docker stop`, or SIGTERM then SIGKILL to the process group; then the stop marker
 *   goes into running_log.txt. A container the Agent started with the run label can be stopped
 *   too. A process the workbench did not start is never signalled: nothing it reads from the run
 *   folders, which the Agent can write, names a pid to kill.
 * - **Work folders.** A job remembers the work folder it started in (./work-folder.ts) and keeps
 *   to it — its folder, its container's mounts, its log — whatever folder is in effect later. The
 *   task list's facts are those of the folder in effect; a record of the same run name left in
 *   another folder is not this run's.
 */
import path from "node:path";
import type { Environment } from "./environment.js";
import type { Exec } from "./exec.js";
import { cliEnv, containerName, dockerRunArgs, RUN_SCRIPT } from "./launch-args.js";
import { RUN_LABEL } from "./machine.js";
import type { LabelledContainer, Machine } from "./machine.js";
import { redact } from "./redact.js";
import { STOP_MARKER_LINE } from "./run-status.js";
import type { LiveFacts } from "./runs.js";
import { appendText, ensureDir, makeDir, removeDir, writeWhole } from "./safe-write.js";
import type { Job, StateStore, StudioState } from "./state.js";
import { placesOf } from "./work-folder.js";
import type { Places } from "./work-folder.js";

/** How often a non-empty queue is looked at. */
export const QUEUE_TICK_MS = 15_000;
/** How long a CLI run has to end after SIGTERM before SIGKILL. */
const KILL_GRACE_MS = 10_000;

export class RunExists extends Error {}

export interface RunnerDeps {
  exec: Exec;
  machine: Machine;
  environment: Environment;
  store: StateStore;
  /** The work folder in effect (./work-folder.ts): where a new run goes. */
  places: () => Places;
  /** The default work folder, which a job of 0.2 (no `root`) started in. */
  defaultRoot: string;
  /** The host folder Docker runs mount as their model cache (made when first needed). */
  hfCache: () => string;
  env: NodeJS.ProcessEnv;
  user: { uid: number; gid: number } | null;
  now: () => number;
  log: (message: string) => void;
  /** Calls `fn` after `ms`; answers a function that cancels it. */
  setTimer: (fn: () => void, ms: number) => () => void;
  sleep: (ms: number) => Promise<void>;
}

const iso = (ms: number) => new Date(ms).toISOString();

export class JobRunner {
  private reconciling: Promise<void> | null = null;
  private again = false;
  private cancelTimer: (() => void) | null = null;
  private disposed = false;

  constructor(private readonly d: RunnerDeps) {}

  /** The work folder a job started in. */
  private rootOf(job: Job): string {
    return job.root ?? this.d.defaultRoot;
  }

  /** A job's own places: where it started, whatever the folder in effect is now. */
  private placesOf(job: Job): Places {
    return placesOf(this.rootOf(job));
  }

  /** Whether a job belongs to the work folder in effect, whose runs the list shows. */
  private here(job: Job): boolean {
    return this.rootOf(job) === this.d.places().root;
  }

  /** A run's folder in the work folder in effect. */
  private runDir(run: string): string {
    return path.join(this.d.places().runsRoot, run);
  }

  /** A job's run folder, in the work folder it started in. */
  private jobDir(job: Job): string {
    return path.join(this.placesOf(job).runsRoot, job.run);
  }

  /**
   * Makes the run's folder, writes its config, queues it and starts it if its GPUs are free. An
   * ended record of the same name from another work folder is replaced: that run keeps its files
   * and its status, and loses only the note that the workbench started it.
   */
  async launch(run: string, savedYaml: string, gpus: readonly number[]): Promise<void> {
    const places = this.d.places();
    if (!makeDir(places.runsRoot, run)) throw new RunExists(run);
    writeWhole(path.join(places.runsRoot, run), "config.yaml", savedYaml);
    const queuedAt = iso(this.d.now());
    await this.d.store.update((s) => {
      s.jobs[run] = {
        run,
        runner: null,
        gpus: [...gpus],
        state: "queued",
        queuedAt,
        startedAt: null,
        endedAt: null,
        image: null,
        container: null,
        pid: null,
        procStart: null,
        stopped: false,
        root: places.root,
      };
      s.queue = [...s.queue.filter((r) => r !== run), run];
    });
    await this.reconcile();
  }

  /**
   * Checks every running job against its container or process, then starts what the queue
   * allows. One at a time: a call while one runs waits for it and runs once more after.
   */
  reconcile(): Promise<void> {
    if (this.reconciling !== null) {
      this.again = true;
      return this.reconciling;
    }
    this.reconciling = (async () => {
      do {
        this.again = false;
        await this.reconcileOnce();
      } while (this.again && !this.disposed);
    })()
      .catch((error) => this.d.log(`reconcile failed: ${error instanceof Error ? error.message : String(error)}`))
      .finally(() => {
        this.reconciling = null;
        this.schedule();
      });
    return this.reconciling;
  }

  private async reconcileOnce(): Promise<void> {
    let state = this.d.store.read();
    const running = Object.values(state.jobs).filter((j) => j.state === "running");
    if (running.length > 0) {
      const containers = running.some((j) => j.runner === "docker") ? await this.d.machine.containers(true) : null;
      const gone = running.filter((j) => this.alive(j, containers) === false).map((j) => j.run);
      if (gone.length > 0) {
        const endedAt = iso(this.d.now());
        state = await this.d.store.update((s) => {
          for (const run of gone) {
            const job = s.jobs[run];
            if (job?.state === "running") {
              job.state = "ended";
              job.endedAt = endedAt;
            }
          }
          return s;
        });
        this.d.machine.invalidate();
      }
    }
    if (state.queue.length === 0) return;
    const choice = await this.d.environment.choose();
    if (!choice.ok) return;
    const gpus = await this.d.machine.gpus(true);
    if (gpus === null) return;
    const held = new Set<number>();
    for (const job of Object.values(state.jobs)) if (job.state === "running") for (const g of job.gpus) held.add(g);
    const wanted = new Set<number>();
    for (const run of state.queue) {
      const job = state.jobs[run];
      if (job === undefined || job.state !== "queued") continue;
      const free = job.gpus.every((g) => {
        const gpu = gpus.find((x) => x.index === g);
        return gpu !== undefined && gpu.processes === 0 && !held.has(g) && !wanted.has(g);
      });
      if (free && job.gpus.length > 0) {
        await this.start(job, choice);
        for (const g of job.gpus) held.add(g);
      } else {
        for (const g of job.gpus) wanted.add(g);
      }
    }
  }

  /** Whether a running job's container or process is alive; null when that cannot be told now. */
  private alive(job: Job, containers: LabelledContainer[] | null): boolean | null {
    if (job.runner === "docker") {
      if (containers === null || job.container === null) return null;
      return containers.some((c) => c.name === job.container);
    }
    if (job.runner === "cli" && job.pid !== null) {
      if (!this.d.exec.groupAlive(job.pid)) return false;
      if (job.procStart === null) return true;
      const now = this.d.exec.startToken(job.pid);
      return now === null || now === job.procStart;
    }
    return false;
  }

  private async start(job: Job, choice: Awaited<ReturnType<Environment["choose"]>>): Promise<void> {
    if (!choice.ok) return;
    const run = job.run;
    const own = this.placesOf(job);
    const dir = this.jobDir(job);
    const startedAt = iso(this.d.now());
    let started: Partial<Job> | null = null;
    let failure: { code: number; lines: string[] } | null = null;
    try {
      if (choice.runner === "docker") {
        const hfCache = this.d.hfCache();
        ensureDir(hfCache);
        const container = containerName(run, own.runsRoot);
        const args = dockerRunArgs(
          { image: choice.image.ref, container, runDir: dir, datasetsDir: own.datasetsDir, hfCache, gpus: job.gpus, user: this.d.user, env: this.d.env },
          RUN_LABEL,
        );
        const r = await this.d.exec.run("docker", args, { timeoutMs: 120_000, env: this.d.env });
        if (r.code === 0) started = { runner: "docker", image: choice.image.ref, container };
        else failure = { code: r.code, lines: (r.stderr || r.stdout).trim().split("\n").slice(0, 20) };
      } else {
        const pid = this.d.exec.spawnDetached("sh", ["-c", RUN_SCRIPT], { cwd: dir, env: cliEnv(this.d.env, job.gpus, this.d.environment.hfHome(), choice.backend) });
        started = { runner: "cli", pid, procStart: this.d.exec.startToken(pid) };
      }
    } catch (error) {
      failure = { code: 127, lines: [`Error: ${error instanceof Error ? error.message : String(error)}`] };
    }
    if (failure !== null) {
      const lines = failure.lines.map((l) => redact(l)).join("\n");
      this.appendLog(dir, `${lines}\nllamafactory-cli exited with status ${failure.code < 0 ? 1 : failure.code}\n`);
    }
    const startedJob = started;
    await this.d.store.update((s) => {
      const j = s.jobs[run];
      if (j === undefined) return;
      s.queue = s.queue.filter((r) => r !== run);
      if (startedJob !== null) Object.assign(j, startedJob, { state: "running", startedAt });
      else Object.assign(j, { state: "ended", startedAt, endedAt: startedAt, runner: choice.runner });
    });
    if (startedJob !== null) {
      const record = { runner: startedJob.runner, gpus: job.gpus, image: startedJob.image ?? null, container: startedJob.container ?? null, pid: startedJob.pid ?? null, startedAt };
      try {
        writeWhole(dir, "launch.json", `${JSON.stringify(record, null, 2)}\n`);
      } catch {
        // informational only: the job's record in state is what counts
      }
    }
    this.d.machine.invalidate();
    this.d.log(`${run}: ${startedJob !== null ? `started (${startedJob.runner}, GPU ${job.gpus.join(",")})` : "failed to start"}`);
  }

  /** Appends to the running_log.txt of the run folder `dir`. */
  private appendLog(dir: string, text: string): void {
    try {
      appendText(dir, "running_log.txt", text);
    } catch (error) {
      this.d.log(`${path.basename(dir)}: could not write running_log.txt (${error instanceof Error ? error.message : String(error)})`);
    }
  }

  /** Stops a queued or running run. `not_stoppable`: the workbench neither started it nor sees its container. */
  async stop(run: string): Promise<"stopped" | "not_stoppable"> {
    const state = this.d.store.read();
    const found = state.jobs[run];
    // A record of the same name from another work folder is not this run's.
    const job = found !== undefined && this.here(found) ? found : undefined;
    if (job?.state === "queued") {
      await this.markStopped(run);
      this.appendLog(this.jobDir(job), `${STOP_MARKER_LINE}\n`);
      return "stopped";
    }
    if (job?.state === "running") {
      if (job.runner === "docker" && job.container !== null) {
        await this.d.exec.run("docker", ["stop", "-t", "10", job.container], { timeoutMs: 60_000 });
      } else if (job.runner === "cli" && job.pid !== null && this.alive(job, null) !== false) {
        this.d.exec.signalGroup(job.pid, "SIGTERM");
        for (let waited = 0; waited < KILL_GRACE_MS && this.d.exec.groupAlive(job.pid); waited += 500) await this.d.sleep(500);
        if (this.d.exec.groupAlive(job.pid)) this.d.exec.signalGroup(job.pid, "SIGKILL");
      }
      this.appendLog(this.jobDir(job), `${STOP_MARKER_LINE}\n`);
      await this.markStopped(run);
      this.d.machine.invalidate();
      await this.reconcile();
      return "stopped";
    }
    const agentContainer = (await this.d.machine.containers(true))?.find((c) => c.runDir === this.runDir(run));
    if (agentContainer !== undefined) {
      await this.d.exec.run("docker", ["stop", "-t", "10", agentContainer.name], { timeoutMs: 60_000 });
      this.appendLog(this.runDir(run), `${STOP_MARKER_LINE}\n`);
      this.d.machine.invalidate();
      return "stopped";
    }
    return "not_stoppable";
  }

  private async markStopped(run: string): Promise<void> {
    const endedAt = iso(this.d.now());
    await this.d.store.update((s) => {
      s.queue = s.queue.filter((r) => r !== run);
      const j = s.jobs[run];
      if (j !== undefined && j.state !== "ended") Object.assign(j, { state: "ended", endedAt, stopped: true });
    });
  }

  /** Deletes an ended run's folder (in the work folder in effect) and its record. */
  async remove(run: string): Promise<void> {
    removeDir(this.d.places().runsRoot, run);
    await this.d.store.update((s) => {
      const job = s.jobs[run];
      if (job !== undefined && this.here(job)) delete s.jobs[run];
      s.queue = s.queue.filter((r) => r !== run);
    });
  }

  /** What the task list needs to know of each run of the work folder in effect beyond its files. */
  async facts(): Promise<(run: string) => LiveFacts> {
    const state = this.d.store.read();
    const runsRoot = this.d.places().runsRoot;
    const running = Object.values(state.jobs).filter((j) => j.state === "running");
    const containers = await this.d.machine.containers();
    const aliveByRun = new Map(running.map((j) => [j.run, this.alive(j, containers)] as const));
    const mine = (run: string) => {
      const job = state.jobs[run];
      return job !== undefined && this.here(job) ? job : undefined;
    };
    const agentRuns = new Set(
      (containers ?? []).filter((c) => path.dirname(c.runDir) === runsRoot && mine(path.basename(c.runDir)) === undefined).map((c) => path.basename(c.runDir)),
    );
    return (run) => {
      const job = mine(run);
      if (job !== undefined) {
        const launch = { origin: "workbench" as const, runner: job.runner, gpus: job.gpus, queuedAt: job.queuedAt, startedAt: job.startedAt };
        if (job.state === "queued") return { queued: true, alive: null, launch, stoppable: true };
        if (job.state === "running") return { queued: false, alive: aliveByRun.get(run) ?? null, launch, stoppable: true };
        return { queued: false, alive: false, launch, stoppable: false };
      }
      if (agentRuns.has(run)) {
        return { queued: false, alive: true, launch: { origin: "agent", runner: "docker", gpus: [], queuedAt: null, startedAt: null }, stoppable: true };
      }
      return { queued: false, alive: null, launch: null, stoppable: false };
    };
  }

  /** Whether a run is queued or running: while one is, the work folder stays where it is. */
  busy(): boolean {
    return Object.values(this.d.store.read().jobs).some((j) => j.state !== "ended");
  }

  /** Which run holds each GPU: a running job's, or the first queued job waiting for it. */
  holders(state: StudioState = this.d.store.read()): Map<number, string> {
    const out = new Map<number, string>();
    for (const job of Object.values(state.jobs)) if (job.state === "running") for (const g of job.gpus) out.set(g, job.run);
    for (const run of state.queue) for (const g of state.jobs[run]?.gpus ?? []) if (!out.has(g)) out.set(g, run);
    return out;
  }

  private schedule(): void {
    if (this.disposed || this.cancelTimer !== null) return;
    if (this.d.store.read().queue.length === 0) return;
    this.cancelTimer = this.d.setTimer(() => {
      this.cancelTimer = null;
      void this.reconcile();
    }, QUEUE_TICK_MS);
  }

  dispose(): void {
    this.disposed = true;
    this.cancelTimer?.();
    this.cancelTimer = null;
  }
}
