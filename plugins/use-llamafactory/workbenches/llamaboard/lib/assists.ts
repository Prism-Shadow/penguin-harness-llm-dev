/**
 * The AI assists: a turn of the launch page's conversation (configure a run from what the user
 * says), 「让 AI 看看」 (diagnose a failed run), 「让 AI 准备环境」 (make the machine able to run
 * LlamaFactory) and 「RSI 自进化」 (two rounds of a finished run's learning rate, ./rsi.ts).
 *
 * Each is a Session of the workbench's Agent, opened with `host.createSession` on the model the
 * user chose (the Project default otherwise) and `allow-all` — the Agent may need to look at the
 * data, the GPUs and Docker — and told in its prompt never to start training (an RSI asks the
 * handler for its rounds instead) and never to run destructive commands. A command the Project's
 * policy still asks about waits for the user, whose page shows it with Allow and Deny. Its turn runs with
 * `host.run`; the job is persisted with its Session id before the turn starts, and settled from
 * `host.sessionResult` when the Session's `task_end` arrives (`host.subscribe`) or when the page
 * asks (`GET`), so a reload or a restart loses nothing. The page follows the Session live itself
 * with the page SDK.
 *
 * A configure or diagnose assist ends by writing `drafts/<id>.yaml` (the config) and
 * `drafts/<id>.json` (the run name, GPUs, a summary for the user, a why per checklist row and an
 * estimate; ./draft-meta.ts) in the work folder's drafts folder; the handler reads them back — no
 * links, capped — as the checklist the page shows under that turn. The user's confirm of that
 * checklist starts the run (routes.ts) and is recorded here as the assist's `started`: one
 * confirm, one run.
 *
 * The launch page is a conversation: the first configure assist opens a Session, and each
 * follow-up the user sends (`follow`: the assist before) is a new assist whose turn runs in that
 * same Session, so the Agent keeps what it found and fetched. The assists of one conversation
 * share a `thread` id (the first one's) and are read back as its turns. Asked for data, the Agent
 * puts the file in the datasets folder and registers it with the Skill's helper.
 *
 * Assists live in the workbench's state, not in a work folder, and run names repeat across work
 * folders and after a delete. So each assist records the work folder it began in and, for a
 * run's assist, when that run was made; a run's page finds its RSI and its diagnosis by both
 * (`list` with `here`).
 */
import { randomBytes } from "node:crypto";
import path from "node:path";
import { configurePrompt, diagnosePrompt, followUpPrompt, preparePrompt, rsiPrompt } from "./assist-prompts.js";
import { checkConfig, toFormYaml } from "./config-check.js";
import { readMeta } from "./draft-meta.js";
import { readJson, readText, regularFile } from "./safe-fs.js";
import type { Assist, StateStore } from "./state.js";
import { RUN_NAME } from "./run-names.js";
import { RSI_MAX_ROUNDS } from "./rsi.js";
import type { AssistKind, AssistView, DatasetInfo, DraftWhy, EnvReport, FailureKind, LaunchDraft, Problem, WorkingAssist } from "./types.js";
import type { Places } from "./work-folder.js";

/** The host calls the assists make. */
export interface AssistHost {
  createSession(opts?: {
    model?: { provider: string; modelId: string };
    approvalMode?: "allow-all" | "deny-all";
  }): Promise<{ sessionId: string }>;
  run(sessionId: string, input: { text: string }[]): Promise<{ sessionId: string; queued: boolean }>;
  sessionStatus(sessionId: string): string;
  sessionResult(sessionId: string): Promise<{ status: "running" | "completed" | "failed"; text: string; error: string | null }>;
  subscribe(sessionId: string, listener: (record: { payload: { type?: string }; origin?: string[] }) => void): () => void;
}

export interface AssistDeps {
  host: AssistHost;
  store: StateStore;
  /** The work folder in effect: where the Agent puts datasets and drafts, and finds runs. */
  places: () => Places;
  env: () => Promise<EnvReport>;
  datasets: () => { builtin: readonly DatasetInfo[]; user: readonly DatasetInfo[] };
  /** The run names taken, for a draft's name. */
  runNames: () => Set<string>;
  now: () => number;
  sleep: (ms: number) => Promise<void>;
  log: (message: string) => void;
}

export interface StartAssist {
  kind: AssistKind;
  lang: "zh" | "en";
  model?: { provider: string; modelId: string };
  /** configure: what the user asked for, and the form as it is. */
  request?: string;
  yaml?: string;
  name?: string;
  gpus?: number[];
  /** configure: the assist this one follows up, in the same Session (the same conversation). */
  follow?: string;
  /** diagnose: the failed run, its error line and kind; rsi: the finished baseline. */
  run?: string;
  error?: string | null;
  failureKind?: FailureKind | null;
  /** rsi: the baseline's curves and config as the prompt shows them, and its learning rate. */
  rsi?: { digest: string; config: string; baseLr: number | null };
  /** diagnose, rsi: when that run was made (`Runs.createdAt`). */
  runCreatedAt?: string | null;
}

/** Which of a run's assists `list` returns: those of the run of that name in the work folder in effect. */
export interface RunHere {
  root: string;
  /** When the run of that name there was made; null when it has no config. */
  runCreatedAt: string | null;
}

export interface DraftResult {
  draft: LaunchDraft | null;
  /** What the Agent says it chose (or found), for the user: plain words, no paths. */
  summary: string | null;
  /** A plain line per checklist row on why the Agent chose its value. */
  why: DraftWhy;
  estimate: string | null;
  /** The config keys the user's request set, as the Agent says. */
  asked: string[];
  problems: Problem[];
}

const DRAFT_CAP = 64 * 1024;
const REQUEST_CAP = 4000;
const ID = /^a-[a-z0-9]{6,32}$/;

/** Why an assist could not start: the one it follows is unknown, or still working. */
export class AssistRefused extends Error {
  constructor(readonly code: "no_such_assist" | "assist_running") {
    super(code);
  }
}

/**
 * The kinds whose assists belong to one run in one work folder: an RSI shows on its baseline's
 * page only, and a diagnosis on its failed run's, never on another work folder's run of the same
 * name nor on a run made again under the name. One saved without a folder (by 0.3.0 or earlier)
 * shows nowhere; asking again makes a new one.
 */
const HERE_BOUND: ReadonlySet<AssistKind> = new Set<AssistKind>(["rsi", "diagnose"]);

const isHere = (a: Assist, here: RunHere): boolean => a.root === here.root && a.runCreatedAt !== null && a.runCreatedAt === here.runCreatedAt;

const view = (a: Assist): AssistView => ({ ...a, started: a.started === null ? null : { ...a.started }, rsi: a.rsi === null ? null : structuredClone(a.rsi) });

export class Assists {
  private readonly watching = new Map<string, () => void>();
  /**
   * Assists saved but whose turn has not been handed to the Session yet. A follow-up shares its
   * Session with the turn before, which reads ended until the new turn starts: it must not be
   * settled with the old turn's answer in between.
   */
  private readonly starting = new Set<string>();

  constructor(private readonly d: AssistDeps) {}

  /** Follows the Sessions of assists still running, after a load. */
  resume(): void {
    for (const a of Object.values(this.d.store.read().assists)) if (a.status === "running") this.watch(a.id, a.sessionId);
  }

  dispose(): void {
    for (const stop of this.watching.values()) stop();
    this.watching.clear();
  }

  async start(input: StartAssist): Promise<AssistView> {
    const id = `a-${this.d.now().toString(36)}${randomBytes(3).toString("hex")}`;
    const [env, data] = [await this.d.env(), this.d.datasets()];
    const places = this.d.places();
    // A follow-up continues the conversation of an assist that has ended, in its Session.
    const followed = input.kind === "configure" && input.follow !== undefined ? this.d.store.read().assists[input.follow] : undefined;
    if (input.kind === "configure" && input.follow !== undefined) {
      if (followed === undefined || followed.kind !== "configure") throw new AssistRefused("no_such_assist");
      if (followed.status === "running") throw new AssistRefused("assist_running");
    }
    const request = (input.request ?? "").slice(0, REQUEST_CAP);
    let prompt: string;
    if (input.kind === "configure") {
      const form = { id, lang: input.lang, request, yaml: input.yaml ?? "", name: input.name ?? "", gpus: input.gpus ?? [], env, builtin: data.builtin, user: data.user, places };
      prompt = followed !== undefined ? followUpPrompt({ ...form, started: this.startedIn(followed.thread ?? followed.id) }) : configurePrompt(form);
    } else if (input.kind === "diagnose") {
      const run = input.run ?? "";
      prompt = diagnosePrompt({
        id,
        lang: input.lang,
        run,
        runDir: path.join(places.runsRoot, run),
        error: input.error ?? null,
        kind: input.failureKind ?? null,
        env,
        builtin: data.builtin,
        user: data.user,
        places,
      });
    } else if (input.kind === "rsi") {
      const run = input.run ?? "";
      prompt = rsiPrompt({
        id,
        lang: input.lang,
        baseline: run,
        runDir: path.join(places.runsRoot, run),
        digest: input.rsi?.digest ?? "",
        config: input.rsi?.config ?? "",
        maxRounds: RSI_MAX_ROUNDS,
      });
    } else {
      prompt = preparePrompt({ env, lang: input.lang, dockerfileHint: "the CUDA 12.8 image from the Dockerfile in your use-llamafactory Skill's reference/docker folder" });
    }

    const sessionId =
      followed !== undefined
        ? followed.sessionId
        : (await this.d.host.createSession({ ...(input.model ? { model: input.model } : {}), approvalMode: "allow-all" })).sessionId;
    const assist: Assist = {
      id,
      kind: input.kind,
      sessionId,
      run: input.kind === "diagnose" || input.kind === "rsi" ? (input.run ?? null) : null,
      status: "running",
      createdAt: new Date(this.d.now()).toISOString(),
      answer: null,
      error: null,
      request: input.kind === "configure" ? request : null,
      thread: input.kind === "configure" ? (followed !== undefined ? (followed.thread ?? followed.id) : id) : null,
      started: null,
      rsi: input.kind === "rsi" ? { baseline: input.run ?? "", baseLr: input.rsi?.baseLr ?? null, rounds: [], stopped: false, conclusion: null } : null,
      root: places.root,
      runCreatedAt: input.kind === "diagnose" || input.kind === "rsi" ? (input.runCreatedAt ?? null) : null,
    };
    this.starting.add(id);
    await this.d.store.update((s) => {
      s.assists[id] = assist;
    });
    this.watch(id, sessionId);
    try {
      await this.d.host.run(sessionId, [{ text: prompt }]);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      await this.save(id, { status: "failed", error: message });
      return view({ ...assist, status: "failed", error: message });
    } finally {
      this.starting.delete(id);
    }
    return view(assist);
  }

  /** One assist, settled from its Session when it has ended. */
  async get(id: string): Promise<AssistView | null> {
    if (!ID.test(id)) return null;
    const a = this.d.store.read().assists[id];
    if (a === undefined) return null;
    if (a.status !== "running") return view(a);
    const settled = await this.settle(id, a.sessionId);
    return settled ?? view(a);
  }

  /**
   * The assists, newest first, optionally only one run's or one kind's. With `here`, an assist of a
   * kind bound to its run's folder (HERE_BOUND) counts only if it began in that work folder on the
   * run made then; one saved without a folder counts nowhere.
   */
  list(filter: { run?: string; kind?: AssistKind; here?: RunHere } = {}): AssistView[] {
    const { run, kind, here } = filter;
    return Object.values(this.d.store.read().assists)
      .filter((a) => (run === undefined || a.run === run) && (kind === undefined || a.kind === kind) && (here === undefined || !HERE_BOUND.has(a.kind) || isHere(a, here)))
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      .map(view);
  }

  /** Whether an assist is working now: while one is, the work folder stays where it is. */
  busy(): boolean {
    return Object.values(this.d.store.read().assists).some((a) => a.status === "running");
  }

  /** The assists working now, oldest first: what holds the work folder. */
  working(): WorkingAssist[] {
    return Object.values(this.d.store.read().assists)
      .filter((a) => a.status === "running")
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt))
      .map((a) => ({ id: a.id, kind: a.kind, run: a.run, sessionId: a.sessionId, createdAt: a.createdAt }));
  }

  /**
   * Settles every assist still marked running whose Session has ended or is gone. Nothing else
   * settles one the page no longer asks about — a page closed, a run deleted, a subscription lost
   * to a restart — and a stale one would hold the work folder for good.
   */
  async sweep(): Promise<void> {
    for (const a of Object.values(this.d.store.read().assists)) if (a.status === "running") await this.settle(a.id, a.sessionId);
  }

  /**
   * A run was deleted: its assists still working (a diagnose, an RSI from it) end as failed, and an
   * RSI is stopped, so they no longer hold the work folder. Their Sessions may still be running —
   * the handler cannot stop a Session — so their ids go back to the page, which stops them.
   */
  async abandonRun(run: string): Promise<string[]> {
    const ids: string[] = [];
    await this.d.store.update((s) => {
      for (const a of Object.values(s.assists)) {
        if (a.status !== "running" || a.run !== run) continue;
        a.status = "failed";
        a.error = `The run ${run} was deleted.`;
        if (a.rsi !== null) a.rsi.stopped = true;
        ids.push(a.id);
      }
    });
    const sessions: string[] = [];
    for (const id of ids) {
      this.watching.get(id)?.();
      this.watching.delete(id);
      const a = this.d.store.read().assists[id];
      if (a !== undefined) sessions.push(a.sessionId);
    }
    return sessions;
  }

  /** Changes assist `id` in the state, one change at a time; null when there is no such assist. */
  async update<T>(id: string, change: (a: Assist) => T): Promise<T | null> {
    return this.d.store.update((s) => {
      const a = s.assists[id];
      return a === undefined ? null : change(a);
    });
  }

  /** The turns of the launch-page conversation `id` belongs to, oldest first, each settled. */
  async thread(id: string): Promise<AssistView[]> {
    if (!ID.test(id)) return [];
    const all = this.d.store.read().assists;
    const one = all[id];
    if (one === undefined || one.kind !== "configure") return [];
    const threadId = one.thread ?? one.id;
    const turns = Object.values(all)
      .filter((a) => a.kind === "configure" && (a.thread ?? a.id) === threadId)
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt));
    const out: AssistView[] = [];
    for (const a of turns) out.push(a.status === "running" ? ((await this.settle(a.id, a.sessionId)) ?? view(a)) : view(a));
    return out;
  }

  /** The runs the checklists of conversation `threadId` started, oldest first. */
  private startedIn(threadId: string): string[] {
    return Object.values(this.d.store.read().assists)
      .filter((a) => a.kind === "configure" && (a.thread ?? a.id) === threadId && a.started !== null)
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt))
      .map((a) => a.started!.run);
  }

  /**
   * Records that the user's confirm of assist `id`'s checklist started `run`. False when it had
   * started one already (or is gone): one confirm, one run.
   */
  async markStarted(id: string, run: string): Promise<boolean> {
    return this.d.store.update((s) => {
      const a = s.assists[id];
      if (a === undefined || a.started !== null) return false;
      a.started = { run, at: new Date(this.d.now()).toISOString() };
      return true;
    });
  }

  /** The `<id>.json` an assist wrote in the drafts folder, or nothing. */
  private meta(id: string): unknown {
    const metaFile = regularFile(this.d.places().draftsDir, `${id}.json`);
    return metaFile === null ? null : readJson(metaFile, DRAFT_CAP);
  }

  /** Whether assist `id` wrote a config its checklist can start. */
  hasDraft(id: string): boolean {
    return this.draft(id, () => []).draft !== null;
  }

  /**
   * The draft an assist wrote, as its checklist shows it, with what the handler found wrong with it.
   * A run name already taken reads as none, so the checklist offers a free one — except by `own`,
   * the run this very checklist started, which took the name it was given.
   */
  draft(id: string, check: (yaml: string, name: string) => Problem[], own?: string): DraftResult {
    if (!ID.test(id)) return { draft: null, summary: null, why: {}, estimate: null, asked: [], problems: [] };
    const places = this.d.places();
    const dir = places.draftsDir;
    const m = readMeta(this.meta(id));
    const said = { summary: m.summary, why: m.why, estimate: m.estimate, asked: m.asked };
    const yamlFile = regularFile(dir, `${id}.yaml`);
    const got = yamlFile === null ? null : readText(yamlFile, DRAFT_CAP);
    if (got === null || got.truncated) return { draft: null, ...said, problems: [] };
    const taken = this.d.runNames();
    const name = RUN_NAME.test(m.name) && (m.name === own || !taken.has(m.name)) ? m.name : "";
    const yaml = toFormYaml(got.text, places.datasetsDir);
    return { draft: { yaml, name, gpus: m.gpus }, ...said, problems: check(yaml, name) };
  }

  private async save(id: string, patch: Partial<Assist>): Promise<AssistView | null> {
    return this.d.store.update((s) => {
      const a = s.assists[id];
      if (a === undefined) return null;
      Object.assign(a, patch);
      return view(a);
    });
  }

  /** Saves the Session's answer once it has ended; null while it still runs. */
  private async settle(id: string, sessionId: string): Promise<AssistView | null> {
    if (this.starting.has(id)) return null;
    let result: Awaited<ReturnType<AssistHost["sessionResult"]>>;
    try {
      result = await this.d.host.sessionResult(sessionId);
    } catch (error) {
      return this.save(id, { status: "failed", error: error instanceof Error ? error.message : String(error) });
    }
    if (result.status === "running") return null;
    const settled =
      result.status === "completed"
        ? await this.save(id, { status: "completed", answer: result.text, error: null })
        : await this.save(id, { status: "failed", error: result.error ?? "The turn failed." });
    this.watching.get(id)?.();
    this.watching.delete(id);
    return settled;
  }

  private watch(id: string, sessionId: string): void {
    if (this.watching.has(id)) return;
    let stop: () => void = () => undefined;
    try {
      stop = this.d.host.subscribe(sessionId, (record) => {
        if (record.origin !== undefined || record.payload.type !== "task_end") return;
        void this.settleWhenIdle(id, sessionId);
      });
    } catch (error) {
      this.d.log(`assist ${id}: could not follow its Session (${error instanceof Error ? error.message : String(error)})`);
    }
    this.watching.set(id, stop);
  }

  /** The main task_end comes a moment before the Session reads idle: wait for idle, then settle. */
  private async settleWhenIdle(id: string, sessionId: string): Promise<void> {
    for (let i = 0; i < 20 && this.d.host.sessionStatus(sessionId) !== "idle"; i++) await this.d.sleep(250);
    if (this.d.host.sessionStatus(sessionId) !== "idle") return; // a queued follow-up started
    await this.settle(id, sessionId);
  }
}

/** Checks a draft as the launch would, for a run name that is not taken yet. */
export function draftChecker(o: {
  runsRoot: string;
  datasetsDir: string;
  builtin: boolean;
  userDatasets: ReadonlySet<string>;
}): (yaml: string, name: string) => Problem[] {
  return (yaml, name) => checkConfig(yaml, { ...o, run: name || "draft" }).problems;
}
