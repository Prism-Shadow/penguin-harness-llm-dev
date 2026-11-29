/**
 * The job runner. A job is a named Docker container (train, predict, the router's API) or a
 * detached process (the pipeline's steps, the gateway, a replay), and its record in host state
 * is the only thing that remembers it: `{id, kind, run, container | pid, status, startedAt,
 * args}`. Nothing waits on a promise. Every status read reconciles the running records against
 * the machine — `docker inspect` for a container, the pid plus the exit file its script writes
 * for a process — so a reload, a rollback or a server restart re-attaches to whatever is still
 * running and settles whatever finished meanwhile.
 *
 *   running ──exit 0──▶ succeeded
 *      │  └──exit ≠ 0─▶ failed
 *      ├──abort──────▶ aborted
 *      └──gone, no exit code──▶ lost
 *
 * At most one job holds a GPU at a time, and one job of a kind runs per run directory.
 */
import fs from "node:fs";
import path from "node:path";
import { conflict, notFound } from "./errors.js";
import type { Exec } from "./exec.js";
import { isFile, readJson, readJsonl, readSlice, tailLines, writeFileAtomic } from "./files.js";
import type { EventSummary } from "./pipeline.js";
import { readEvents } from "./pipeline.js";
import type { DockerJob } from "./recipes.js";
import { containerName, dockerRunArgv } from "./recipes.js";
import type { Store } from "./state.js";
import type { ApiErrorBody, Job, JobKind, JobStatus, State } from "./types.js";
import { TERMINAL } from "./types.js";

export interface JobFiles {
  dir: string;
  log: string;
  events: string;
  exit: string;
  script: string;
}

export function jobFiles(dataDir: string, id: string): JobFiles {
  const dir = path.join(dataDir, "jobs", id);
  return {
    dir,
    log: path.join(dir, "log.txt"),
    events: path.join(dir, "events.jsonl"),
    exit: path.join(dir, "exit"),
    script: path.join(dir, "run.sh"),
  };
}

/** Quotes one word for /bin/sh. */
export function shQuote(word: string): string {
  return `'${word.replaceAll("'", `'\\''`)}'`;
}

/** What happens when a job settles; an error turns a success into a failure. */
export type SettleHook = (job: Job, files: JobFiles) => Promise<ApiErrorBody | null> | ApiErrorBody | null;

export interface RunnerDeps {
  exec: Exec;
  store: Store;
  dataDir: string;
  now?: () => Date;
  /** Per-kind work on a success: converting predictions, recording a checkpoint. */
  onSuccess?: Partial<Record<JobKind, SettleHook>>;
  /** Per-kind bookkeeping once a job ended, however it ended (a replay's live spend). */
  onEnd?: Partial<Record<JobKind, (job: Job, files: JobFiles) => Promise<void> | void>>;
  log?: (message: string) => void;
}

export interface ProcessSpec {
  kind: JobKind;
  run: string;
  args: Record<string, unknown>;
  /** The executable and its arguments. */
  command: string;
  argv: readonly string[];
  cwd: string;
  env: Record<string, string>;
}

export interface DockerSpec {
  kind: JobKind;
  run: string;
  args: Record<string, unknown>;
  gpu: number;
  /** Files written into the job directory before the container starts (its YAML). */
  files: Record<string, string>;
  docker: Omit<DockerJob, "name" | "jobDir" | "gpu" | "labels">;
}

let counter = 0;

export function newJobId(now: Date): string {
  counter = (counter + 1) % 1296;
  const rand = Math.floor(Math.random() * 1296).toString(36).padStart(2, "0");
  return `j${now.getTime().toString(36)}${counter.toString(36).padStart(2, "0")}${rand}`;
}

export class JobRunner {
  private readonly now: () => Date;

  constructor(private readonly deps: RunnerDeps) {
    this.now = deps.now ?? (() => new Date());
  }

  files(id: string): JobFiles {
    return jobFiles(this.deps.dataDir, id);
  }

  /** The running job of `kind` on `run`, if any. */
  static runningOf(state: State, kind: JobKind, run: string): Job | undefined {
    return state.jobs.find((job) => job.status === "running" && job.kind === kind && job.run === run);
  }

  static gpuHolder(state: State, gpu: number): Job | undefined {
    return state.jobs.find((job) => job.status === "running" && job.gpu === gpu);
  }

  private refuseDuplicate(state: State, kind: JobKind, run: string): void {
    const running = JobRunner.runningOf(state, kind, run);
    if (running)
      throw conflict(
        "job_running",
        `A ${kind} job (${running.id}) is already running on run ${run}`,
        `Wait for it (GET /jobs/${running.id}) or abort it (POST /jobs/${running.id}/abort).`,
      );
  }

  /** Starts a detached process job. */
  async startProcess(spec: ProcessSpec): Promise<Job> {
    return this.deps.store.update(async (state) => {
      this.refuseDuplicate(state, spec.kind, spec.run);
      const now = this.now();
      const id = newJobId(now);
      const f = this.files(id);
      fs.mkdirSync(f.dir, { recursive: true });
      const line = [spec.command, ...spec.argv].map(shQuote).join(" ");
      const script = [
        "#!/bin/sh",
        `# router-lab job ${id} (${spec.kind}, run ${spec.run})`,
        `cd ${shQuote(spec.cwd)} || exit 1`,
        `${line} > ${shQuote(f.events)} 2> ${shQuote(f.log)}`,
        `echo $? > ${shQuote(`${f.exit}.tmp`)} && mv ${shQuote(`${f.exit}.tmp`)} ${shQuote(f.exit)}`,
        "",
      ].join("\n");
      writeFileAtomic(f.script, script, 0o700);
      const job: Job = {
        id,
        kind: spec.kind,
        run: spec.run,
        runtime: "process",
        status: "running",
        startedAt: now.toISOString(),
        args: spec.args,
      };
      try {
        job.pid = this.deps.exec.spawnDetached(f.script, { cwd: f.dir, env: spec.env });
      } catch (error) {
        job.status = "failed";
        job.endedAt = now.toISOString();
        job.error = {
          code: "spawn_failed",
          message: error instanceof Error ? error.message : String(error),
          next: "Check the uv path and the pipeline directory in the settings.",
        };
      }
      state.jobs.push(job);
      return job;
    });
  }

  /** Starts a Docker job on `spec.gpu`, refusing when another job holds that GPU. */
  async startDocker(spec: DockerSpec): Promise<Job> {
    return this.deps.store.update(async (state) => {
      this.refuseDuplicate(state, spec.kind, spec.run);
      const holder = JobRunner.gpuHolder(state, spec.gpu);
      if (holder)
        throw conflict(
          "gpu_busy",
          `GPU ${spec.gpu} is held by ${holder.kind} job ${holder.id}`,
          `Wait for job ${holder.id} to finish or abort it (POST /jobs/${holder.id}/abort).`,
        );
      const now = this.now();
      const id = newJobId(now);
      const f = this.files(id);
      fs.mkdirSync(path.join(f.dir, "home"), { recursive: true });
      for (const [name, content] of Object.entries(spec.files)) writeFileAtomic(path.join(f.dir, name), content);
      const name = containerName(spec.kind, spec.run, id);
      const argv = dockerRunArgv({
        ...spec.docker,
        name,
        jobDir: f.dir,
        gpu: spec.gpu,
        labels: { "router-lab.job": id, "router-lab.kind": spec.kind, "router-lab.run": spec.run },
      });
      // What ran, for the log view and for anyone reproducing it by hand.
      writeFileAtomic(path.join(f.dir, "docker-run.txt"), `docker ${argv.map((a) => (/^[\w./:=@,-]+$/.test(a) ? a : shQuote(a))).join(" ")}\n`);
      const job: Job = {
        id,
        kind: spec.kind,
        run: spec.run,
        runtime: "docker",
        container: name,
        gpu: spec.gpu,
        status: "running",
        startedAt: now.toISOString(),
        args: spec.args,
      };
      const started = await this.deps.exec.run("docker", argv, { timeoutMs: 120_000 });
      if (started.code !== 0) {
        job.status = "failed";
        job.endedAt = this.now().toISOString();
        job.error = {
          code: "docker_run_failed",
          message: (started.stderr || started.stdout).trim().slice(0, 2000) || `docker run exited ${started.code}`,
          next: "Check that Docker runs for this user, the image is pulled and the GPU id exists.",
        };
        await this.deps.exec.run("docker", ["rm", "-f", name], { timeoutMs: 30_000 });
      }
      state.jobs.push(job);
      return job;
    });
  }

  /**
   * Settles every running job whose container or process has ended. Cheap when nothing is
   * running; called on every status read and when the workbench loads.
   */
  async reconcile(): Promise<void> {
    // One reconcile at a time: a second caller shares the one in flight, so a job settles once.
    if (this.reconciling) return this.reconciling;
    this.reconciling = this.reconcileOnce().finally(() => {
      this.reconciling = null;
    });
    return this.reconciling;
  }

  private reconciling: Promise<void> | null = null;

  private async reconcileOnce(): Promise<void> {
    const running = this.deps.store.read().jobs.filter((job) => job.status === "running");
    if (running.length === 0) return;
    const outcomes = new Map<string, Partial<Job>>();
    for (const job of running) {
      const outcome = await this.probe(job);
      if (outcome !== null) outcomes.set(job.id, outcome);
    }
    if (outcomes.size === 0) return;
    // Per-kind work happens before the record is saved, so a failed conversion shows as a failure.
    for (const job of running) {
      const outcome = outcomes.get(job.id);
      if (!outcome || outcome.status !== "succeeded") continue;
      const hook = this.deps.onSuccess?.[job.kind];
      if (!hook) continue;
      try {
        const error = await hook({ ...job, ...outcome }, this.files(job.id));
        if (error) Object.assign(outcome, { status: "failed" as JobStatus, error });
      } catch (error) {
        Object.assign(outcome, {
          status: "failed" as JobStatus,
          error: {
            code: "settle_failed",
            message: error instanceof Error ? error.message : String(error),
            next: `Read the log (GET /jobs/${job.id}/logs) and start the step again.`,
          },
        });
      }
    }
    const settled = await this.deps.store.update((state) => {
      const ids = new Set<string>();
      for (const job of state.jobs) {
        const outcome = outcomes.get(job.id);
        // Abort may have settled it meanwhile.
        if (outcome && job.status === "running") {
          Object.assign(job, outcome);
          ids.add(job.id);
        }
      }
      return ids;
    });
    for (const job of running) {
      if (!settled.has(job.id)) continue;
      if (job.runtime === "docker" && job.container)
        await this.deps.exec.run("docker", ["rm", "-f", job.container], { timeoutMs: 30_000 });
      await this.ended({ ...job, ...outcomes.get(job.id) });
    }
  }

  private async ended(job: Job): Promise<void> {
    const hook = this.deps.onEnd?.[job.kind];
    if (!hook) return;
    try {
      await hook(job, this.files(job.id));
    } catch (error) {
      this.deps.log?.(`router-lab: ${job.kind} job ${job.id} bookkeeping failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /** What became of a running job; null while it still runs. */
  private async probe(job: Job): Promise<Partial<Job> | null> {
    const f = this.files(job.id);
    const ended = () => this.now().toISOString();
    if (job.runtime === "process") {
      if (job.pid !== undefined && this.deps.exec.alive(job.pid, f.script)) return null;
      const code = readExit(f.exit);
      if (code === null)
        return {
          status: "lost",
          endedAt: ended(),
          exitCode: null,
          error: {
            code: "job_lost",
            message: "The process ended without writing an exit code (killed, or the machine restarted)",
            next: "Start the step again; finished work is kept and skipped.",
          },
        };
      return code === 0
        ? { status: "succeeded", endedAt: ended(), exitCode: 0 }
        : { status: "failed", endedAt: ended(), exitCode: code, error: processError(job, f) };
    }
    const inspected = await this.deps.exec.run("docker", ["inspect", "--format", "{{json .State}}", job.container ?? ""], {
      timeoutMs: 30_000,
    });
    if (inspected.code === 0) {
      let docker: { Running?: boolean; Status?: string; ExitCode?: number; OOMKilled?: boolean } = {};
      try {
        docker = JSON.parse(inspected.stdout.trim()) as typeof docker;
      } catch {
        return null;
      }
      if (docker.Running || docker.Status === "created" || docker.Status === "restarting") return null;
      const code = readExit(f.exit) ?? docker.ExitCode ?? null;
      if (code === 0) return { status: "succeeded", endedAt: ended(), exitCode: 0 };
      return {
        status: "failed",
        endedAt: ended(),
        exitCode: code,
        error: dockerError(job, f, docker.OOMKilled === true),
      };
    }
    // No such container: it was removed, or the daemon lost it. The exit file still tells.
    const code = readExit(f.exit);
    if (code === 0) return { status: "succeeded", endedAt: ended(), exitCode: 0 };
    if (code !== null) return { status: "failed", endedAt: ended(), exitCode: code, error: dockerError(job, f, false) };
    return {
      status: "lost",
      endedAt: ended(),
      exitCode: null,
      error: {
        code: "job_lost",
        message: `Container ${job.container} is gone and left no exit code`,
        next: "Start the step again.",
      },
    };
  }

  /** Stops a running job: the container, or the process group. */
  async abort(id: string): Promise<Job> {
    const job = this.deps.store.read().jobs.find((item) => item.id === id);
    if (!job) throw notFound("no_job", `No job ${id}`, "GET /jobs lists the jobs.");
    if (job.status !== "running") return job;
    if (job.runtime === "docker" && job.container) {
      await this.deps.exec.run("docker", ["stop", "-t", "10", job.container], { timeoutMs: 60_000 });
      await this.deps.exec.run("docker", ["rm", "-f", job.container], { timeoutMs: 30_000 });
    } else if (job.pid !== undefined) {
      this.deps.exec.killGroup(job.pid, "SIGTERM");
      // A process that ignores SIGTERM is killed a little later; best effort, nothing waits on it.
      const timer = setTimeout(() => this.forceKill(job), 10_000);
      timer.unref();
    }
    let settled = false;
    const result = await this.deps.store.update((state) => {
      const current = state.jobs.find((item) => item.id === id);
      if (!current) throw notFound("no_job", `No job ${id}`, "GET /jobs lists the jobs.");
      if (current.status === "running") {
        current.status = "aborted";
        current.endedAt = this.now().toISOString();
        current.exitCode = null;
        settled = true;
      }
      return current;
    });
    if (settled) await this.ended(result);
    return result;
  }

  /** Hard-stops a process job that ignored SIGTERM (called by a later abort). */
  forceKill(job: Job): void {
    if (job.runtime === "process" && job.pid !== undefined && this.deps.exec.alive(job.pid, this.files(job.id).script))
      this.deps.exec.killGroup(job.pid, "SIGKILL");
  }

  logs(id: string, cursor: number, stream: "log" | "events"): { text: string; cursor: number; size: number } {
    const f = this.files(id);
    return readSlice(stream === "events" ? f.events : f.log, cursor);
  }

  events(id: string): EventSummary {
    return readEvents(this.files(id).events);
  }
}

function readExit(file: string): number | null {
  if (!isFile(file)) return null;
  const n = Number.parseInt(fs.readFileSync(file, "utf8").trim(), 10);
  return Number.isFinite(n) ? n : null;
}

function processError(job: Job, f: JobFiles): ApiErrorBody {
  const summary = readEvents(f.events);
  const message =
    (typeof summary.error?.message === "string" ? summary.error.message : null) ??
    tailLines(f.log, 3).join(" | ") ??
    "the process failed";
  if (/budget/i.test(message))
    return {
      code: "budget",
      message,
      next: "Raise the labeling budget in the settings, or label with what was answered so far.",
    };
  return { code: "job_failed", message: message || "the process failed", next: `Read the log: GET /jobs/${job.id}/logs.` };
}

function dockerError(job: Job, f: JobFiles, oom: boolean): ApiErrorBody {
  if (oom)
    return {
      code: "out_of_memory",
      message: "The container ran out of memory",
      next: "Lower the batch size or the cutoff length and train again.",
    };
  const tail = tailLines(f.log, 4).join(" | ");
  const cuda = /CUDA out of memory|OutOfMemoryError/i.test(tail);
  return cuda
    ? { code: "cuda_oom", message: tail, next: "Lower the batch size (raise gradient accumulation) and train again." }
    : { code: "job_failed", message: tail || "the container failed", next: `Read the log: GET /jobs/${job.id}/logs.` };
}

/** A job as the API answers it: the record plus what its files say now. */
export interface JobView extends Job {
  terminal: boolean;
  progress: Record<string, unknown> | null;
  result: Record<string, unknown> | null;
  spentCny: number | null;
  logTail: string[];
}

export function jobView(runner: JobRunner, job: Job): JobView {
  const terminal = TERMINAL.includes(job.status);
  const base: JobView = { ...job, terminal, progress: null, result: null, spentCny: null, logTail: [] };
  const f = runner.files(job.id);
  if (job.runtime === "process") {
    const events = runner.events(job.id);
    base.progress = events.progress;
    base.result = events.done;
    // Only answer and replay spend money; other commands report the run's labeling spend.
    if (job.kind === "answer" || job.kind === "replay") base.spentCny = events.spentCny;
    base.logTail = events.logs.slice(-5);
  }
  if (base.logTail.length === 0) base.logTail = tailLines(f.log, 5);
  return base;
}

/** LlamaFactory's `trainer_log.jsonl`: one line per logging step. */
export interface LossPoint {
  step: number;
  loss: number | null;
  evalLoss: number | null;
  lr: number | null;
  epoch: number | null;
}

export interface TrainProgress {
  points: LossPoint[];
  totalSteps: number | null;
  percentage: number | null;
  elapsed: string | null;
  remaining: string | null;
  /**
   * The step whose checkpoint is kept, the one with the lowest validation loss: from the
   * trainer's state once training has ended, else the lowest validation loss logged so far. Null
   * without a validation loss, or when the trainer kept the last checkpoint rather than the best.
   */
  best: { step: number; evalLoss: number | null } | null;
}

/**
 * The best checkpoint's step as the trainer recorded it (`trainer_state.json`, written when
 * training ends): undefined before that, null when it kept the last checkpoint, not the best.
 */
function recordedBest(dir: string): { step: number; evalLoss: number | null } | null | undefined {
  const state = readJson<Record<string, unknown>>(path.join(dir, "trainer_state.json"));
  if (!state) return undefined;
  const metric = typeof state.best_metric === "number" ? state.best_metric : null;
  if (typeof state.best_global_step === "number") return { step: state.best_global_step, evalLoss: metric };
  const m = typeof state.best_model_checkpoint === "string" ? /checkpoint-(\d+)\/?$/.exec(state.best_model_checkpoint) : null;
  return m ? { step: Number(m[1]), evalLoss: metric } : null;
}

export function readTrainerLog(file: string): TrainProgress {
  const rows = readJsonl<Record<string, unknown>>(file);
  const num = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : null);
  const points: LossPoint[] = [];
  let last: Record<string, unknown> | null = null;
  for (const row of rows) {
    const step = num(row.current_steps);
    if (step === null) continue;
    last = row;
    points.push({ step, loss: num(row.loss), evalLoss: num(row.eval_loss), lr: num(row.lr), epoch: num(row.epoch) });
  }
  const evals = points.filter((p) => p.evalLoss !== null);
  const lowest = evals.reduce<LossPoint | null>((min, p) => (min === null || p.evalLoss! < min.evalLoss! ? p : min), null);
  return {
    points,
    best: (() => {
      const recorded = recordedBest(path.dirname(file));
      if (recorded !== undefined) return recorded;
      return lowest ? { step: lowest.step, evalLoss: lowest.evalLoss } : null;
    })(),
    totalSteps: last ? num(last.total_steps) : null,
    percentage: last ? num(last.percentage) : null,
    elapsed: last && typeof last.elapsed_time === "string" ? last.elapsed_time : null,
    remaining: last && typeof last.remaining_time === "string" ? last.remaining_time : null,
  };
}
