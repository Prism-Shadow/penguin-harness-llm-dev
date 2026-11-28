/**
 * The workbench's document in host state, and the one lock every read-modify-write goes
 * through, so two requests (or a request and a job's settlement) never lose each other's write.
 */
import type { Job, LiveSpend, RunMeta, State } from "./types.js";

/** How many finished jobs are kept; running ones are never dropped. */
const KEEP_FINISHED = 300;

export interface StateHost {
  getState(): unknown;
  setState(state: unknown): Promise<void>;
}

export function emptyState(): State {
  return { v: 1, settings: {}, runs: [], jobs: [], deploy: null, live: { spentCny: 0, ifStrongCny: 0, requests: 0 } };
}

/** Reads host state, tolerating null (a first load) and fields a newer shape added. */
export function readState(host: StateHost): State {
  const raw = host.getState();
  if (raw === null || typeof raw !== "object") return emptyState();
  const doc = structuredClone(raw) as Partial<State>;
  const base = emptyState();
  return {
    v: 1,
    settings: doc.settings && typeof doc.settings === "object" ? doc.settings : base.settings,
    runs: Array.isArray(doc.runs) ? (doc.runs as RunMeta[]) : [],
    jobs: Array.isArray(doc.jobs) ? (doc.jobs as Job[]) : [],
    deploy: doc.deploy ?? null,
    live: { ...base.live, ...(doc.live as LiveSpend | undefined) },
  };
}

export class Store {
  private chain: Promise<unknown> = Promise.resolve();

  constructor(private readonly host: StateHost) {}

  read(): State {
    return readState(this.host);
  }

  /**
   * Runs `change` on a fresh copy of the state under the lock and saves what it returns; the
   * result is the second element. Changes run one at a time, in call order.
   */
  update<T>(change: (state: State) => Promise<T> | T): Promise<T> {
    const run = this.chain.then(async () => {
      const state = readState(this.host);
      const result = await change(state);
      trimJobs(state);
      await this.host.setState(state);
      return result;
    });
    this.chain = run.catch(() => undefined);
    return run;
  }
}

function trimJobs(state: State): void {
  const finished = state.jobs.filter((job) => job.status !== "running");
  if (finished.length <= KEEP_FINISHED) return;
  const drop = new Set(finished.slice(0, finished.length - KEEP_FINISHED).map((job) => job.id));
  state.jobs = state.jobs.filter((job) => !drop.has(job.id));
}
