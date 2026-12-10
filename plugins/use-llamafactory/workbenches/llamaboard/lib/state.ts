/**
 * The workbench's own document (`host.getState()` / `host.setState()`): the jobs it started and
 * their queue, the AI assists it opened, what it learned of each Docker image, and the work
 * folder the user chose (./work-folder.ts) with the ones used before. Files stay the
 * truth about a run; this holds only what files cannot say — which process or container is a
 * run's, which GPUs it was given, what waits for a GPU — so the queue and every Stop survive a
 * reload and a server restart.
 *
 * Only the handler writes it, through one queue of read/modify/write steps (`update`), so two
 * requests never lose each other's change. What comes back from disk is checked field by field:
 * an entry that does not hold up is dropped, never trusted.
 */
import { RUN_NAME } from "./safe-fs.js";
import type { AssistKind, AssistStarted, RsiRecord, RsiRound } from "./types.js";

export interface Job {
  run: string;
  /** How it runs; null while queued (chosen when it starts). */
  runner: "docker" | "cli" | null;
  gpus: number[];
  state: "queued" | "running" | "ended";
  queuedAt: string;
  startedAt: string | null;
  endedAt: string | null;
  /** The Docker image, for a Docker run. */
  image: string | null;
  /** The container's name, for a Docker run. */
  container: string | null;
  /** The process group, for a CLI run. */
  pid: number | null;
  /** When that process started (Linux), so a reused pid is never mistaken for it. */
  procStart: string | null;
  /** The user stopped it. */
  stopped: boolean;
  /** The work folder it started in (./work-folder.ts); null for a job of 0.2, which had only the default one. */
  root: string | null;
}

export interface Assist {
  id: string;
  kind: AssistKind;
  sessionId: string;
  run: string | null;
  status: "running" | "completed" | "failed";
  createdAt: string;
  answer: string | null;
  error: string | null;
  /** configure: what the user asked, in their words. */
  request: string | null;
  /** configure: the id of the first assist of its conversation (its own id for the first). */
  thread: string | null;
  /** The run the user started by confirming its checklist (`POST /assists/<id>/confirm`). */
  started: AssistStarted | null;
  /** rsi: its baseline, its rounds and how it ended (./rsi.ts). */
  rsi: RsiRecord | null;
  /** The work folder it began in (./work-folder.ts); null for one saved before assists recorded it. */
  root: string | null;
  /** diagnose, rsi: when its run was made (`Runs.createdAt`), so a run made again under the name is not this one's. */
  runCreatedAt: string | null;
}

export interface ImageProbe {
  torch: string | null;
  cuda: string | null;
  checkedAt: string;
}

export interface StudioState {
  jobs: Record<string, Job>;
  /** Queued runs, first in line first. */
  queue: string[];
  assists: Record<string, Assist>;
  /** By Docker image id. */
  images: Record<string, ImageProbe>;
  /** The work folder the user chose (./work-folder.ts); null: the workbench's own data folder. */
  workRoot: string | null;
  /** Work folders used before, newest first. */
  recentRoots: string[];
}

export const emptyState = (): StudioState => ({ jobs: {}, queue: [], assists: {}, images: {}, workRoot: null, recentRoots: [] });

/** A folder path as a state file may hold one: absolute, bounded, no NUL. */
const folder = (v: unknown): string | null =>
  typeof v === "string" && v.length > 0 && v.length <= 1024 && (v.startsWith("/") || /^[A-Za-z]:[\\/]/.test(v)) && !v.includes("\0") ? v : null;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const int = (v: unknown): number | null => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : null);

function readJob(run: string, v: unknown): Job | null {
  if (!isObject(v)) return null;
  const state = v.state === "queued" || v.state === "running" || v.state === "ended" ? v.state : null;
  const queuedAt = str(v.queuedAt);
  if (state === null || queuedAt === null) return null;
  const gpus = Array.isArray(v.gpus) ? v.gpus.map(int).filter((g): g is number => g !== null) : [];
  return {
    run,
    runner: v.runner === "docker" || v.runner === "cli" ? v.runner : null,
    gpus,
    state,
    queuedAt,
    startedAt: str(v.startedAt),
    endedAt: str(v.endedAt),
    image: str(v.image),
    container: str(v.container),
    pid: int(v.pid),
    procStart: str(v.procStart),
    stopped: v.stopped === true,
    root: folder(v.root),
  };
}

function readAssist(id: string, v: unknown): Assist | null {
  if (!isObject(v)) return null;
  const kind = v.kind === "configure" || v.kind === "diagnose" || v.kind === "prepare" || v.kind === "rsi" ? v.kind : null;
  const status = v.status === "running" || v.status === "completed" || v.status === "failed" ? v.status : null;
  const sessionId = str(v.sessionId);
  const createdAt = str(v.createdAt);
  if (kind === null || status === null || sessionId === null || createdAt === null) return null;
  return {
    id,
    kind,
    sessionId,
    run: str(v.run),
    status,
    createdAt,
    answer: str(v.answer),
    error: str(v.error),
    request: str(v.request),
    thread: str(v.thread),
    started: readStarted(v.started),
    rsi: kind === "rsi" ? readRsi(v.rsi) : null,
    root: folder(v.root),
    runCreatedAt: typeof v.runCreatedAt === "string" && v.runCreatedAt.length <= 64 ? v.runCreatedAt : null,
  };
}

const TEXT_CAP = 2000;
const text = (v: unknown): string | null => (typeof v === "string" && v.length <= TEXT_CAP ? v : null);
const rate = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) && v > 0 && v < 1 ? v : null);

/** An RSI record as the state may hold one; a baseline that is no run name reads as none. */
function readRsi(v: unknown): RsiRecord | null {
  if (!isObject(v)) return null;
  const baseline = str(v.baseline);
  if (baseline === null || !RUN_NAME.test(baseline)) return null;
  const rounds: RsiRound[] = [];
  if (Array.isArray(v.rounds)) {
    for (const r of v.rounds) {
      if (!isObject(r)) continue;
      const run = str(r.run);
      const lr = rate(r.lr);
      const why = text(r.why);
      const at = str(r.at);
      if (run === null || !RUN_NAME.test(run) || lr === null || why === null || at === null) continue;
      rounds.push({ round: rounds.length + 1, run, lr, why, at });
    }
  }
  const c = isObject(v.conclusion) ? v.conclusion : null;
  const best = c !== null ? str(c.best) : null;
  const summary = c !== null ? text(c.summary) : null;
  return {
    baseline,
    baseLr: rate(v.baseLr),
    rounds,
    stopped: v.stopped === true,
    conclusion: best !== null && RUN_NAME.test(best) && summary !== null ? { best, summary } : null,
  };
}

/** A started run as the state may hold it: a run name and a time; anything else reads as none. */
function readStarted(v: unknown): AssistStarted | null {
  if (!isObject(v)) return null;
  const run = str(v.run);
  const at = str(v.at);
  return run !== null && RUN_NAME.test(run) && at !== null && at.length <= 64 ? { run, at } : null;
}

/** The state document as read from disk, every entry checked; null or junk reads as empty. */
export function readState(raw: unknown): StudioState {
  const out = emptyState();
  if (!isObject(raw)) return out;
  if (isObject(raw.jobs)) {
    for (const [run, v] of Object.entries(raw.jobs)) {
      const job = readJob(run, v);
      if (job !== null) out.jobs[run] = job;
    }
  }
  if (Array.isArray(raw.queue)) {
    for (const run of raw.queue) if (typeof run === "string" && out.jobs[run]?.state === "queued" && !out.queue.includes(run)) out.queue.push(run);
  }
  // A queued job missing from the queue goes to its end, so nothing waits forever unseen.
  for (const job of Object.values(out.jobs)) if (job.state === "queued" && !out.queue.includes(job.run)) out.queue.push(job.run);
  if (isObject(raw.assists)) {
    for (const [id, v] of Object.entries(raw.assists)) {
      const assist = readAssist(id, v);
      if (assist !== null) out.assists[id] = assist;
    }
  }
  if (isObject(raw.images)) {
    for (const [id, v] of Object.entries(raw.images)) {
      if (!isObject(v) || str(v.checkedAt) === null) continue;
      out.images[id] = { torch: str(v.torch), cuda: str(v.cuda), checkedAt: str(v.checkedAt)! };
    }
  }
  out.workRoot = folder(raw.workRoot);
  if (Array.isArray(raw.recentRoots)) {
    for (const v of raw.recentRoots) {
      const p = folder(v);
      if (p !== null && !out.recentRoots.includes(p) && out.recentRoots.length < 5) out.recentRoots.push(p);
    }
  }
  return out;
}

/** The host's two state calls, which is all this module needs of it. */
export interface StateHost {
  getState(): unknown;
  setState(state: unknown): Promise<void>;
}

/** The most assists kept; the oldest settled ones go first. */
export const MAX_ASSISTS = 40;

export class StateStore {
  private chain: Promise<unknown> = Promise.resolve();

  constructor(private readonly host: StateHost) {}

  /** A copy of the current document. */
  read(): StudioState {
    return readState(structuredClone(this.host.getState()));
  }

  /**
   * Runs `change` on a fresh copy and saves the result, one change at a time. What `change`
   * returns is passed on; a change that throws saves nothing.
   */
  update<T>(change: (draft: StudioState) => T | Promise<T>): Promise<T> {
    const next = this.chain.then(async () => {
      const draft = this.read();
      const result = await change(draft);
      trimAssists(draft);
      await this.host.setState(draft);
      return result;
    });
    this.chain = next.catch(() => undefined);
    return next;
  }
}

function trimAssists(state: StudioState): void {
  const all = Object.values(state.assists).sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  let extra = all.length - MAX_ASSISTS;
  for (const assist of all) {
    if (extra <= 0) break;
    if (assist.status === "running") continue;
    delete state.assists[assist.id];
    extra--;
  }
}
