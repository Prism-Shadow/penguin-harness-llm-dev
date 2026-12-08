/**
 * The AI assists: 「AI 帮我配置」 (configure a run from a sentence), 「让 AI 看看」 (diagnose a
 * failed run) and 「让 AI 准备环境」 (make the machine able to run LlamaFactory).
 *
 * Each is a Session of the workbench's Agent, opened with `host.createSession` on the model the
 * user chose (the Project default otherwise) and `allow-all` — the Agent may need to look at the
 * data, the GPUs and Docker — and told in its prompt never to start training. Its turn runs with
 * `host.run`; the job is persisted with its Session id before the turn starts, and settled from
 * `host.sessionResult` when the Session's `task_end` arrives (`host.subscribe`) or when the page
 * asks (`GET`), so a reload or a restart loses nothing. The page follows the Session live itself
 * with the page SDK.
 *
 * A configure or diagnose assist ends by writing `drafts/<id>.yaml` (the config) and
 * `drafts/<id>.json` (the run name, GPUs and a summary for the user) in the work folder's drafts
 * folder; the handler reads them back — no links, capped — as the launch form's draft.
 *
 * The launch page is a conversation: the first configure assist opens a Session, and each
 * follow-up the user sends (`follow`: the assist before) is a new assist whose turn runs in that
 * same Session, so the Agent keeps what it found and fetched. The assists of one conversation
 * share a `thread` id (the first one's) and are read back as its turns. Asked for data, the Agent
 * puts the file in the datasets folder and registers it with the Skill's helper.
 */
import { randomBytes } from "node:crypto";
import path from "node:path";
import { configurePrompt, diagnosePrompt, followUpPrompt, preparePrompt } from "./assist-prompts.js";
import { checkConfig, toFormYaml } from "./config-check.js";
import { readJson, readText, regularFile } from "./safe-fs.js";
import type { Assist, StateStore } from "./state.js";
import { RUN_NAME } from "./run-names.js";
import type { AssistKind, AssistView, DatasetInfo, EnvReport, FailureKind, LaunchDraft, Problem, ThreadTurn } from "./types.js";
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
  /** diagnose: the failed run, its error line and kind. */
  run?: string;
  error?: string | null;
  failureKind?: FailureKind | null;
}

export interface DraftResult {
  draft: LaunchDraft | null;
  /** What the Agent says it chose (or found), for the user: plain words, no paths. */
  summary: string | null;
  problems: Problem[];
}

const DRAFT_CAP = 64 * 1024;
const SUMMARY_CAP = 600;
const REQUEST_CAP = 4000;
const ID = /^a-[a-z0-9]{6,32}$/;

/** Why an assist could not start: the one it follows is unknown, or still working. */
export class AssistRefused extends Error {
  constructor(readonly code: "no_such_assist" | "assist_running") {
    super(code);
  }
}

const view = (a: Assist): AssistView => ({ ...a });

/** A summary as the page shows it: text only, one paragraph of a few lines at most. */
function cleanSummary(v: unknown): string | null {
  if (typeof v !== "string") return null;
  const text = v.replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, "").replace(/\s*\n\s*/g, " ").trim();
  if (text === "") return null;
  return text.length > SUMMARY_CAP ? `${text.slice(0, SUMMARY_CAP - 1)}…` : text;
}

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
      prompt = followed !== undefined ? followUpPrompt(form) : configurePrompt(form);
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
      run: input.kind === "diagnose" ? (input.run ?? null) : null,
      status: "running",
      createdAt: new Date(this.d.now()).toISOString(),
      answer: null,
      error: null,
      request: input.kind === "configure" ? request : null,
      thread: input.kind === "configure" ? (followed !== undefined ? (followed.thread ?? followed.id) : id) : null,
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

  /** The assists, newest first, optionally only one run's or one kind's. */
  list(filter: { run?: string; kind?: AssistKind } = {}): AssistView[] {
    return Object.values(this.d.store.read().assists)
      .filter((a) => (filter.run === undefined || a.run === filter.run) && (filter.kind === undefined || a.kind === filter.kind))
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
      .map(view);
  }

  /** Whether an assist is working now: while one is, the work folder stays where it is. */
  busy(): boolean {
    return Object.values(this.d.store.read().assists).some((a) => a.status === "running");
  }

  /** The turns of the launch-page conversation `id` belongs to, oldest first, with what the Agent said in each. */
  async thread(id: string): Promise<ThreadTurn[]> {
    if (!ID.test(id)) return [];
    const all = this.d.store.read().assists;
    const one = all[id];
    if (one === undefined || one.kind !== "configure") return [];
    const threadId = one.thread ?? one.id;
    const turns = Object.values(all)
      .filter((a) => a.kind === "configure" && (a.thread ?? a.id) === threadId)
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt));
    const out: ThreadTurn[] = [];
    for (const a of turns) {
      const settled = a.status === "running" ? ((await this.settle(a.id, a.sessionId)) ?? view(a)) : view(a);
      out.push({
        id: a.id,
        status: settled.status,
        request: a.request,
        summary: settled.status === "completed" ? cleanSummary(this.meta(a.id).summary) : null,
        error: settled.error,
        createdAt: a.createdAt,
      });
    }
    return out;
  }

  /** The `<id>.json` an assist wrote in the drafts folder, or nothing. */
  private meta(id: string): Record<string, unknown> {
    const metaFile = regularFile(this.d.places().draftsDir, `${id}.json`);
    const meta = metaFile === null ? null : readJson(metaFile, DRAFT_CAP);
    return typeof meta === "object" && meta !== null && !Array.isArray(meta) ? (meta as Record<string, unknown>) : {};
  }

  /** The draft an assist wrote, as the launch form takes it, with what the handler found wrong with it. */
  draft(id: string, check: (yaml: string, name: string) => Problem[]): DraftResult {
    if (!ID.test(id)) return { draft: null, summary: null, problems: [] };
    const places = this.d.places();
    const dir = places.draftsDir;
    const m = this.meta(id);
    const summary = cleanSummary(m.summary);
    const yamlFile = regularFile(dir, `${id}.yaml`);
    const got = yamlFile === null ? null : readText(yamlFile, DRAFT_CAP);
    if (got === null || got.truncated) return { draft: null, summary, problems: [] };
    const taken = this.d.runNames();
    let name = typeof m.name === "string" && RUN_NAME.test(m.name) ? m.name : "";
    if (name !== "" && taken.has(name)) name = "";
    const gpus = Array.isArray(m.gpus) ? m.gpus.filter((g): g is number => typeof g === "number" && Number.isInteger(g) && g >= 0) : [];
    const yaml = toFormYaml(got.text, places.datasetsDir);
    return { draft: { yaml, name, gpus }, summary, problems: check(yaml, name) };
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
