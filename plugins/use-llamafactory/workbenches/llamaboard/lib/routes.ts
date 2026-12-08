/**
 * The workbench's API. Every answer is JSON; every refusal is `{ error: { code, message } }`,
 * with `problems` when a config or a launch was refused.
 *
 *   GET    /paths                       { workDir, runsRoot, datasetsDir, draftsDir } — the folders the Agent works in
 *   GET    /settings                    WorkFolderView: the work folder in effect, the ones used before
 *   POST   /settings/check              { path } → WorkFolderCheck
 *   PUT    /settings                    { path | null, confirm? } → { settings: WorkFolderView }; null is the default
 *   GET    /env                         EnvReport: GPUs, runner, image, Hub; whether a run can start
 *   GET    /runs                        { runsRoot, runs: RunSummary[] }, newest first
 *   POST   /runs                        { name, yaml, gpus } → 201 RunStarted { run, link }: checks, writes, queues, starts
 *   GET    /runs/<run>                  { run: RunSummary }
 *   POST   /runs/<run>/stop             { run } — stops a queued or running run
 *   DELETE /runs/<run>                  { deleted } — an ended run's folder
 *   GET    /runs/<run>/retrain          LaunchDraft: its config under the next free name
 *   GET    /runs/<run>/curves           RunCurves
 *   GET    /runs/<run>/config           RunConfig
 *   GET    /runs/<run>/results?rows=N   RunResults, the first N predictions (default 20, at most 200)
 *   GET    /runs/<run>/log?lines=N      RunLog, the last N lines (default 200, at most 2000)
 *   POST   /config/check                { yaml, name?, gpus? } → { problems }
 *   GET    /datasets                    { builtin, user, uploadLimitBytes, datasetsDir }
 *   POST   /datasets?name=<file>        the file's bytes → 201 DatasetPreview
 *   POST   /datasets/register           { file, name? } → 201 DatasetPreview: a file already in the folder
 *   GET    /datasets/<name>             DatasetPreview
 *   GET    /assists?run=&kind=          { assists: AssistView[] }, newest first
 *   POST   /assists                     StartAssist → 201 { assist }
 *   GET    /assists/<id>                AssistDetail { assist, draft, summary, why, estimate, problems, suggested, started }
 *   GET    /assists/<id>/thread         { turns: ThreadTurn[] }: the conversation it belongs to, each turn with its checklist
 *   POST   /assists/<id>/confirm        { yaml, name, gpus } → 201 RunStarted: the user confirmed that assist's
 *                                       checklist (edited or not); checked and started exactly as POST /runs.
 *                                       404 no such assist; 409 not_ready_to_confirm (running, failed, no
 *                                       draft, a prepare); 409 already_started (one confirm, one run);
 *                                       400 config_refused with problems
 *
 * Every folder is the work folder's in effect (./work-folder.ts) at the time of the request. A
 * started run comes with `link`, the Web App address of its task page (./task-link.ts).
 */
import { AssistRefused, draftChecker } from "./assists.js";
import type { Assists, StartAssist } from "./assists.js";
import { checkConfig, toFormYaml } from "./config-check.js";
import type { Scalar } from "./config-check.js";
import { BUILTIN_DATASETS, DatasetError, UPLOAD_LIMIT_BYTES } from "./datasets.js";
import type { Datasets } from "./datasets.js";
import type { Environment } from "./environment.js";
import { RunExists } from "./job-runner.js";
import type { JobRunner } from "./job-runner.js";
import { nextName, RUN_NAME } from "./run-names.js";
import { MAX_LOG_LINES, MAX_PREDICTION_ROWS } from "./runs.js";
import type { Runs } from "./runs.js";
import { isRealDir } from "./safe-fs.js";
import type { ApiErrorBody, AssistDetail, AssistKind, AssistView, DraftCard, FailureKind, LaunchDraft, Problem, RunStarted, ThreadTurn } from "./types.js";
import { WorkFolderBusy } from "./work-folder.js";
import type { Places, WorkFolder } from "./work-folder.js";

export interface Request {
  method: string;
  path: string;
  query: Record<string, string>;
  body?: unknown;
  bytes?: Uint8Array;
}

export interface Response {
  status: number;
  body: unknown;
}

export interface Studio {
  folder: WorkFolder;
  /** The runs and the datasets of the work folder in effect. */
  runs: () => Runs;
  datasets: () => Datasets;
  runner: JobRunner;
  environment: Environment;
  assists: Assists;
  /** The Web App address of a run's task page, or null. */
  link: (run: string) => string | null;
}

const fail = (status: number, code: string, message: string, extra: Record<string, unknown> = {}): Response => ({
  status,
  body: { error: { code, message } satisfies ApiErrorBody, ...extra },
});

function count(raw: string | undefined, fallback: number, max: number): number {
  const n = raw === undefined ? fallback : Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? Math.min(n, max) : fallback;
}

/** Why a file the Agent put in the datasets folder was not registered, in words it can act on. */
const REGISTER_REFUSED: Partial<Record<string, string>> = {
  bad_name: "Name a .json or .jsonl file directly in the datasets folder (a file name, no folder), and a dataset name of letters, digits, '.', '_' and '-'.",
  no_file: "There is no such regular file in the datasets folder (a link is not followed).",
  unknown_format: "Its rows are none of LlamaFactory's formats: alpaca, ShareGPT, OpenAI messages, preference pairs or plain text.",
  name_taken: "That dataset name is registered to another file: choose another name.",
};

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const gpuList = (v: unknown): number[] =>
  Array.isArray(v) ? [...new Set(v.filter((g): g is number => typeof g === "number" && Number.isInteger(g) && g >= 0))].sort((a, b) => a - b) : [];

export function createApi(studio: Studio): { handle(req: Request): Promise<Response> } {
  const { runner, environment, assists, folder } = studio;
  const places = (): Places => folder.places();

  async function list() {
    await runner.reconcile();
    return studio.runs().list(await runner.facts());
  }

  /** Checks a launch the way POST /runs does; the problems, and the text to save when there are none. */
  async function checkLaunch(name: string, yaml: string, gpus: number[], forLaunch: boolean): Promise<{ problems: Problem[]; saved: string | null; builtin: boolean; values: Map<string, Scalar> }> {
    const { runsRoot, datasetsDir } = places();
    const runs = studio.runs();
    const datasets = studio.datasets();
    const env = await environment.report(runner.holders());
    // While the images are still being checked the demo data is not refused: a launch waits for
    // the check anyway (not_ready), and the form would otherwise flag a dataset that is fine.
    const builtin = env.builtinDatasets || env.missing === "checking_image";
    const problems: Problem[] = [];
    if (forLaunch || name !== "") {
      if (!RUN_NAME.test(name)) problems.push({ code: "bad_run_name", value: name.slice(0, 64) });
      else if (runs.names().includes(name)) problems.push({ code: "run_exists", value: name });
    }
    if (forLaunch || gpus.length > 0) {
      if (gpus.length === 0) problems.push({ code: "no_gpu" });
      for (const g of gpus) if (!env.gpus.some((x) => x.index === g)) problems.push({ code: "unknown_gpu", value: String(g) });
    }
    if (forLaunch && !env.ready) problems.push({ code: "not_ready", value: env.missing ?? undefined });
    const checked = checkConfig(yaml, { runsRoot, run: RUN_NAME.test(name) ? name : "run", datasetsDir, builtin, userDatasets: datasets.names() });
    problems.push(...checked.problems);
    return { problems, saved: problems.length === 0 ? checked.saved : null, builtin, values: checked.values };
  }

  /** Checks, writes and starts a run: the one way a run starts, for POST /runs and a confirmed checklist. */
  async function startRun(name: string, yaml: string, gpus: number[]): Promise<Response> {
    const { problems, saved, values } = await checkLaunch(name, yaml, gpus, true);
    if (problems.length > 0 || saved === null) return fail(400, "config_refused", "The run was not started: see problems.", { problems });
    const usedDatasets = ["dataset", "eval_dataset"].flatMap((key) => {
      const v = values.get(key);
      return typeof v === "string" ? v.split(",").map((s) => s.trim()) : [];
    });
    studio.datasets().ensureRegistered(usedDatasets);
    try {
      await runner.launch(name, saved, gpus);
    } catch (error) {
      if (error instanceof RunExists) return fail(409, "run_exists", `A run named ${name} already exists.`, { problems: [{ code: "run_exists", value: name }] });
      throw error;
    }
    const facts = await runner.facts();
    const started: RunStarted = { run: studio.runs().summary(name, facts(name)), link: studio.link(name) };
    return { status: 201, body: started };
  }

  async function launch(body: unknown): Promise<Response> {
    if (!isObject(body) || typeof body.yaml !== "string" || typeof body.name !== "string") {
      return fail(400, "bad_request", "POST /runs takes { name, yaml, gpus }.");
    }
    return startRun(body.name, body.yaml, gpuList(body.gpus));
  }

  /** A run's own config as a checklist edits it, under `name`, on the GPUs it ran on; null without a config. */
  async function runDraft(run: string, name: string): Promise<LaunchDraft | null> {
    const runs = studio.runs();
    if (!runs.has(run)) return null;
    const config = runs.configFile(run);
    if (config.text === null) return null;
    const facts = (await runner.facts())(run);
    return { yaml: toFormYaml(config.text, places().datasetsDir), name, gpus: facts.launch?.gpus ?? [] };
  }

  async function retrain(run: string): Promise<Response> {
    const draft = await runDraft(run, nextName(run, new Set(studio.runs().names())));
    if (draft === null) return fail(404, "no_config", `${run} has no config.yaml to start again from.`);
    return { status: 200, body: draft };
  }

  /** Checks a draft as the launch would, for the work folder and machine as they are now. */
  async function checker(): Promise<(yaml: string, name: string) => Problem[]> {
    const env = await environment.report(runner.holders());
    const { runsRoot, datasetsDir } = places();
    const builtin = env.builtinDatasets || env.missing === "checking_image";
    return draftChecker({ runsRoot, datasetsDir, builtin, userDatasets: studio.datasets().names() });
  }

  /**
   * The checklist an assist's turn drafted, as the page shows it. Once its confirm started a run,
   * the checklist is that run as it started — its config, name and GPUs — read-only, and the
   * Agent's own draft stays beside it as `suggested`, so the rows the user changed say so.
   */
  async function cardOf(a: AssistView, check: (yaml: string, name: string) => Problem[]): Promise<DraftCard> {
    if (a.status !== "completed" || a.kind === "prepare") return { draft: null, summary: null, why: {}, estimate: null, problems: [], suggested: null, started: null };
    const got = assists.draft(a.id, check, a.started?.run);
    if (a.started === null) return { ...got, suggested: got.draft, started: null };
    const ran = await runDraft(a.started.run, a.started.run);
    return { ...got, draft: ran ?? got.draft, problems: [], suggested: got.draft, started: { ...a.started, link: studio.link(a.started.run) } };
  }

  /** The user's confirm of an assist's checklist: the one way an assist's draft starts a run. */
  const confirming = new Set<string>();
  async function confirm(id: string, body: unknown): Promise<Response> {
    const assist = await assists.get(id);
    if (assist === null) return fail(404, "no_such_assist", "No such assist.");
    if (assist.started !== null) {
      const run = assist.started.run;
      return fail(409, "already_started", `This checklist already started ${run}; a change is a new run (Retrain it from its task).`, { run, link: studio.link(run) });
    }
    if (assist.kind === "prepare" || assist.status !== "completed" || !assists.hasDraft(id)) {
      return fail(409, "not_ready_to_confirm", "This assist has no finished checklist to confirm.");
    }
    if (!isObject(body) || typeof body.yaml !== "string" || typeof body.name !== "string") {
      return fail(400, "bad_request", "POST /assists/<id>/confirm takes { yaml, name, gpus }.");
    }
    // A second confirm while the first is starting the run is the same click twice.
    if (confirming.has(id)) return fail(409, "already_started", "This checklist is starting its run.");
    confirming.add(id);
    try {
      const res = await startRun(body.name, body.yaml, gpuList(body.gpus));
      if (res.status === 201) await assists.markStarted(id, body.name);
      return res;
    } finally {
      confirming.delete(id);
    }
  }

  async function startAssist(body: unknown): Promise<Response> {
    if (!isObject(body)) return fail(400, "bad_request", "POST /assists takes { kind, … }.");
    const kind = body.kind === "configure" || body.kind === "diagnose" || body.kind === "prepare" ? (body.kind as AssistKind) : null;
    if (kind === null) return fail(400, "bad_request", "kind is configure, diagnose or prepare.");
    const model =
      isObject(body.model) && typeof body.model.provider === "string" && typeof body.model.modelId === "string"
        ? { provider: body.model.provider, modelId: body.model.modelId }
        : undefined;
    const input: StartAssist = { kind, lang: body.lang === "zh" ? "zh" : "en", model };
    if (kind === "configure") {
      if (typeof body.request !== "string" || body.request.trim() === "") return fail(400, "bad_request", "Say what to train.");
      input.request = body.request.slice(0, 4000);
      input.yaml = typeof body.yaml === "string" ? body.yaml.slice(0, 64 * 1024) : "";
      input.name = typeof body.name === "string" ? body.name.slice(0, 128) : "";
      input.gpus = gpuList(body.gpus);
      if (typeof body.follow === "string") input.follow = body.follow;
    }
    if (kind === "diagnose") {
      const runs = studio.runs();
      const run = typeof body.run === "string" ? body.run : "";
      if (!RUN_NAME.test(run) || !runs.has(run)) return fail(404, "no_such_run", `No run ${run.slice(0, 64)}.`);
      await runner.reconcile();
      const summary = runs.summary(run, (await runner.facts())(run));
      input.run = run;
      input.error = summary.failure?.line ?? summary.statusDetail;
      input.failureKind = (summary.failure?.kind ?? null) as FailureKind | null;
    }
    try {
      const assist = await assists.start(input);
      return { status: 201, body: { assist } };
    } catch (error) {
      if (error instanceof AssistRefused) {
        return error.code === "no_such_assist"
          ? fail(404, "no_such_assist", "There is no conversation to follow up.")
          : fail(409, "assist_running", "The Agent is still answering the last message.");
      }
      throw error;
    }
  }

  async function getAssist(id: string): Promise<Response> {
    const assist = await assists.get(id);
    if (assist === null) return fail(404, "no_such_assist", "No such assist.");
    const detail: AssistDetail = { assist, ...(await cardOf(assist, await checker())) };
    return { status: 200, body: detail };
  }

  async function thread(id: string): Promise<Response> {
    const views = await assists.thread(id);
    const check = await checker();
    const turns: ThreadTurn[] = [];
    for (const a of views) turns.push({ id: a.id, status: a.status, request: a.request, error: a.error, createdAt: a.createdAt, ...(await cardOf(a, check)) });
    return { status: 200, body: { turns } };
  }

  /** The work folder settings: what is in effect, a check of another, and the switch to it. */
  async function settings(method: string, sub: string | undefined, body: unknown): Promise<Response> {
    if (sub === undefined && method === "GET") {
      await runner.reconcile();
      return { status: 200, body: folder.view() };
    }
    if (sub === "check" && method === "POST") {
      if (!isObject(body) || typeof body.path !== "string") return fail(400, "bad_request", "POST /settings/check takes { path }.");
      return { status: 200, body: folder.check(body.path) };
    }
    if (sub === undefined && method === "PUT") {
      if (!isObject(body) || !(typeof body.path === "string" || body.path === null)) return fail(400, "bad_request", "PUT /settings takes { path, confirm? }; path null is the default folder.");
      await runner.reconcile();
      try {
        const { problems, view } = await folder.set(body.path as string | null, body.confirm === true);
        if (view === null) return fail(400, "folder_refused", "The work folder was not changed: see problems.", { problems });
        return { status: 200, body: { settings: view } };
      } catch (error) {
        if (error instanceof WorkFolderBusy) return fail(409, "folder_busy", "A run is queued or running, or the AI is working: the work folder can change once they end.", { problems: [{ code: "busy" }] });
        throw error;
      }
    }
    return fail(405, "method_not_allowed", `${method} /settings${sub === undefined ? "" : `/${sub}`} is not a route.`);
  }

  async function route(req: Request, segments: string[]): Promise<Response> {
    const [head, second, third] = segments;
    const method = req.method.toUpperCase();
    if (head === "paths" && segments.length === 1 && method === "GET") {
      const p = places();
      return { status: 200, body: { workDir: p.root, runsRoot: p.runsRoot, datasetsDir: p.datasetsDir, draftsDir: p.draftsDir } };
    }
    if (head === "settings" && segments.length <= 2) return settings(method, second, req.body);
    if (head === "env" && segments.length === 1 && method === "GET") return { status: 200, body: await environment.report(runner.holders()) };

    if (head === "config" && second === "check" && segments.length === 2 && method === "POST") {
      const body = isObject(req.body) ? req.body : {};
      const yaml = typeof body.yaml === "string" ? body.yaml : "";
      const { problems } = await checkLaunch(typeof body.name === "string" ? body.name : "", yaml, gpuList(body.gpus), false);
      return { status: 200, body: { problems } };
    }

    if (head === "datasets") {
      const datasets = studio.datasets();
      if (segments.length === 1 && method === "GET") {
        const env = await environment.report(runner.holders());
        return { status: 200, body: { builtin: env.builtinDatasets ? BUILTIN_DATASETS : [], user: datasets.list(), uploadLimitBytes: UPLOAD_LIMIT_BYTES, datasetsDir: places().datasetsDir } };
      }
      if (segments.length === 1 && method === "POST") {
        const bytes = req.bytes ?? (typeof req.body === "string" ? new TextEncoder().encode(req.body) : null);
        const name = req.query.name ?? "";
        if (bytes === null) return fail(400, "no_file", "Send the file's bytes with ?name=<file name>.");
        try {
          return { status: 201, body: datasets.upload(name, bytes) };
        } catch (error) {
          if (error instanceof DatasetError) return fail(400, `upload_${error.code}`, `The file was not added: ${error.code}.`, { limitBytes: UPLOAD_LIMIT_BYTES });
          throw error;
        }
      }
      if (segments.length === 2 && second === "register" && method === "POST") {
        const body = isObject(req.body) ? req.body : {};
        if (typeof body.file !== "string" || (body.name !== undefined && typeof body.name !== "string")) return fail(400, "bad_request", "POST /datasets/register takes { file, name? }.");
        try {
          return { status: 201, body: datasets.register(body.file, body.name as string | undefined) };
        } catch (error) {
          if (error instanceof DatasetError) return fail(400, `register_${error.code}`, REGISTER_REFUSED[error.code] ?? `The file was not registered: ${error.code}.`);
          throw error;
        }
      }
      if (segments.length === 2 && method === "GET") {
        const preview = datasets.preview(second!);
        return preview === null ? fail(404, "no_such_dataset", "No such dataset.") : { status: 200, body: preview };
      }
    }

    if (head === "assists") {
      if (segments.length === 1 && method === "POST") return startAssist(req.body);
      if (segments.length === 1 && method === "GET") {
        const kind = req.query.kind === "configure" || req.query.kind === "diagnose" || req.query.kind === "prepare" ? req.query.kind : undefined;
        return { status: 200, body: { assists: assists.list({ run: req.query.run || undefined, kind }) } };
      }
      if (segments.length === 2 && method === "GET") return getAssist(second!);
      if (segments.length === 3 && third === "thread" && method === "GET") return thread(second!);
      if (segments.length === 3 && third === "confirm" && method === "POST") return confirm(second!, req.body);
    }

    if (head !== "runs") return fail(404, "no_such_route", `No route ${req.method} ${req.path}.`);
    const { runsRoot } = places();
    const runs = studio.runs();
    if (!isRealDir(runsRoot)) return fail(409, "runs_root_unusable", `The runs root ${runsRoot} is missing or is a link; it must be a real directory.`);
    if (segments.length === 1) {
      if (method === "GET") return { status: 200, body: { runsRoot, runs: await list() } };
      if (method === "POST") return launch(req.body);
      return fail(405, "method_not_allowed", `${req.method} /runs is not a route.`);
    }
    const run = second!;
    if (!RUN_NAME.test(run))
      return fail(400, "bad_run_name", `"${run.slice(0, 64)}" is not a run name: one folder name of letters, digits, dots, dashes and underscores.`);
    if (!runs.has(run)) return fail(404, "no_such_run", `No run ${run} under ${runsRoot}.`);

    if (segments.length === 2) {
      if (method === "GET") {
        await runner.reconcile();
        return { status: 200, body: { run: runs.summary(run, (await runner.facts())(run)) } };
      }
      if (method === "DELETE") {
        await runner.reconcile();
        const summary = runs.summary(run, (await runner.facts())(run));
        if (!summary.canDelete) return fail(409, "run_live", `${run} is ${summary.status}: stop it before deleting it.`);
        await runner.remove(run);
        return { status: 200, body: { deleted: run } };
      }
      return fail(405, "method_not_allowed", `${req.method} /runs/${run} is not a route.`);
    }
    if (segments.length === 3) {
      if (method === "POST" && third === "stop") {
        const result = await runner.stop(run);
        if (result === "not_stoppable") return fail(409, "not_stoppable", `${run} was not started by the workbench and has no container it can stop.`);
        return { status: 200, body: { run: runs.summary(run, (await runner.facts())(run)) } };
      }
      if (method !== "GET") return fail(405, "method_not_allowed", `${req.method} ${req.path} is not a route.`);
      switch (third) {
        case "retrain":
          return retrain(run);
        case "curves":
          return { status: 200, body: runs.curves(run) };
        case "config":
          return { status: 200, body: runs.configFile(run) };
        case "results":
          return { status: 200, body: runs.results(run, count(req.query.rows, 20, MAX_PREDICTION_ROWS)) };
        case "log":
          return { status: 200, body: runs.log(run, count(req.query.lines, 200, MAX_LOG_LINES)) };
      }
    }
    return fail(404, "no_such_route", `No route ${req.method} ${req.path}.`);
  }

  return {
    async handle(req: Request): Promise<Response> {
      let segments: string[];
      try {
        segments = req.path
          .split("/")
          .filter((s) => s !== "")
          .map((s) => decodeURIComponent(s));
      } catch {
        return fail(400, "bad_path", `Not a path this workbench answers: ${req.path}`);
      }
      try {
        return await route(req, segments);
      } catch (error) {
        return fail(500, "internal", error instanceof Error ? error.message : String(error));
      }
    },
  };
}
