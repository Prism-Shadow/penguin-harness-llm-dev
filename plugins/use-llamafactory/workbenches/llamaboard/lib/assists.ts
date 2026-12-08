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
 * `drafts/<id>.json` (the run name and GPUs) in the workbench's data folder; the handler reads
 * them back — no links, capped — as the launch form's draft.
 */
import { randomBytes } from "node:crypto";
import path from "node:path";
import { configurePrompt, diagnosePrompt, preparePrompt } from "./assist-prompts.js";
import type { Places } from "./assist-prompts.js";
import { checkConfig, toFormYaml } from "./config-check.js";
import { readJson, readText, regularFile } from "./safe-fs.js";
import type { Assist, StateStore } from "./state.js";
import { RUN_NAME } from "./run-names.js";
import type { AssistKind, AssistView, DatasetInfo, EnvReport, FailureKind, LaunchDraft, Problem } from "./types.js";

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
  places: Places & { runsRoot: string };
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
const ID = /^a-[a-z0-9]{6,32}$/;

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
    let prompt: string;
    if (input.kind === "configure") {
      prompt = configurePrompt({
        id,
        lang: input.lang,
        request: input.request ?? "",
        yaml: input.yaml ?? "",
        name: input.name ?? "",
        gpus: input.gpus ?? [],
        env,
        builtin: data.builtin,
        user: data.user,
        places: this.d.places,
      });
    } else if (input.kind === "diagnose") {
      const run = input.run ?? "";
      prompt = diagnosePrompt({
        id,
        lang: input.lang,
        run,
        runDir: path.join(this.d.places.runsRoot, run),
        error: input.error ?? null,
        kind: input.failureKind ?? null,
        env,
        builtin: data.builtin,
        user: data.user,
        places: this.d.places,
      });
    } else {
      prompt = preparePrompt({ env, lang: input.lang, dockerfileHint: "the CUDA 12.8 image from the Dockerfile in your use-llamafactory Skill's reference/docker folder" });
    }

    const { sessionId } = await this.d.host.createSession({ ...(input.model ? { model: input.model } : {}), approvalMode: "allow-all" });
    const assist: Assist = {
      id,
      kind: input.kind,
      sessionId,
      run: input.kind === "diagnose" ? (input.run ?? null) : null,
      status: "running",
      createdAt: new Date(this.d.now()).toISOString(),
      answer: null,
      error: null,
    };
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

  /** The draft an assist wrote, as the launch form takes it, with what the handler found wrong with it. */
  draft(id: string, check: (yaml: string, name: string) => Problem[]): DraftResult {
    if (!ID.test(id)) return { draft: null, summary: null, problems: [] };
    const dir = this.d.places.draftsDir;
    const metaFile = regularFile(dir, `${id}.json`);
    const meta = metaFile === null ? null : readJson(metaFile, DRAFT_CAP);
    const m = typeof meta === "object" && meta !== null && !Array.isArray(meta) ? (meta as Record<string, unknown>) : {};
    const summary = cleanSummary(m.summary);
    const yamlFile = regularFile(dir, `${id}.yaml`);
    const got = yamlFile === null ? null : readText(yamlFile, DRAFT_CAP);
    if (got === null || got.truncated) return { draft: null, summary, problems: [] };
    const taken = this.d.runNames();
    let name = typeof m.name === "string" && RUN_NAME.test(m.name) ? m.name : "";
    if (name !== "" && taken.has(name)) name = "";
    const gpus = Array.isArray(m.gpus) ? m.gpus.filter((g): g is number => typeof g === "number" && Number.isInteger(g) && g >= 0) : [];
    const yaml = toFormYaml(got.text, this.d.places.datasetsDir);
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
