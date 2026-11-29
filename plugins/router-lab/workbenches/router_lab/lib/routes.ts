/**
 * The one JSON API the page and the Agent both use. Every route answers JSON; a refusal is
 * `{ error: { code, message, next } }` with a 4xx status. See skills/router-lab/SKILL.md for
 * the table the Agent reads.
 */
import fs from "node:fs";
import path from "node:path";
import { ApiError, asErrorBody, badRequest, conflict, notFound } from "./errors.js";
import type { Exec } from "./exec.js";
import { isDir, isFile, readJson } from "./files.js";
import type { JobRunner, JobView } from "./jobs.js";
import { jobView, readTrainerLog } from "./jobs.js";
import type { Fetch } from "./deploy.js";
import { ask, deploymentActive, deployStatus } from "./deploy.js";
import { summarizeMetrics } from "./metrics.js";
import { predictionHistogram, predictionsOf } from "./histogram.js";
import { operatingCurve } from "./operating.js";
import { tierPresets } from "./tiers.js";
import {
  BUNDLED_RUN,
  bundledData,
  checkpointViews,
  datasetStats,
  findRun,
  materializeBundled,
  metricNames,
  readMetrics,
  requireInput,
  runDir,
  runView,
  writeCheckpointMeta,
} from "./runs.js";
import type { StepName } from "./runs.js";
import { effectiveSettings, parseSettingsPatch } from "./settings.js";
import type { Store } from "./state.js";
import type { Env, Plan } from "./steps.js";
import {
  answerPlan,
  apiPlan,
  collectPlan,
  evaluatePlan,
  gatewayPlan,
  imagePlan,
  labelPlan,
  predictPlan,
  previewOf,
  replayPlan,
  trainPlan,
} from "./steps.js";
import type { Job, RunMeta, Settings } from "./types.js";
import { TERMINAL } from "./types.js";
import { choice, name, number, object, text } from "./validate.js";

export interface Request {
  method: string;
  path: string;
  query: Record<string, string>;
  body: unknown;
}

export interface Response {
  status?: number;
  body?: unknown;
}

export interface Ctx {
  store: Store;
  runner: JobRunner;
  exec: Exec;
  fetch: Fetch;
  defaults: Settings;
  /** The resolved environment for the settings now in effect. */
  env(settings: Settings): Env;
}

const STEPS: readonly StepName[] = ["collect", "answer", "label", "train", "predict", "evaluate"];

const settingsOf = (ctx: Ctx): Settings => effectiveSettings(ctx.store.read().settings, ctx.defaults);

function views(ctx: Ctx, jobs: readonly Job[]): JobView[] {
  return jobs.map((job) => jobView(ctx.runner, job));
}

/** Each GPU's index, name and compute capability, from nvidia-smi; empty when there is none. */
async function gpus(ctx: Ctx): Promise<{ index: number; name: string; capability: number }[]> {
  const res = await ctx.exec.run("nvidia-smi", ["--query-gpu=index,name,compute_cap", "--format=csv,noheader"], { timeoutMs: 15_000 });
  if (res.code !== 0) return [];
  return res.stdout
    .trim()
    .split("\n")
    .map((line) => line.split(",").map((part) => part.trim()))
    .filter((parts) => parts.length === 3)
    .map(([index, name, cap]) => ({ index: Number(index), name: name!, capability: Number(cap) }));
}

/**
 * The environment check the page's notice and the Agent's first step read: each check `ok`, and
 * when one is not, `fix` says what to do. A Blackwell GPU (compute capability 12) without the
 * image explains why the official image will not do.
 */
async function doctor(ctx: Ctx, settings: Settings) {
  const env = ctx.env(settings);
  const docker = await ctx.exec.run("docker", ["version", "--format", "{{.Server.Version}}"], { timeoutMs: 15_000 });
  const image =
    docker.code === 0
      ? await ctx.exec.run("docker", ["image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", settings.image], { timeoutMs: 15_000 })
      : null;
  const imageOk = image !== null && image.code === 0;
  const imageId = imageOk ? image.stdout.trim().split(" ")[0]! : null;
  const cards = await gpus(ctx);
  const blackwell = cards.some((card) => card.capability >= 12);
  const pipeline = env.packageDir !== null && isFile(path.join(env.packageDir, "pipeline", "pyproject.toml"));
  const building = ctx.store.read().jobs.find((job) => job.kind === "image" && job.status === "running");
  const checks = {
    docker: { ok: docker.code === 0, version: docker.code === 0 ? docker.stdout.trim() : null, fix: "Install Docker with the NVIDIA runtime and let this user run it." },
    gpus: {
      ok: cards.some((card) => card.index === settings.trainGpu) && cards.some((card) => card.index === settings.serveGpu),
      list: cards,
      blackwell,
      fix: `Set trainGpu and serveGpu in the settings to GPUs nvidia-smi lists.`,
    },
    image: {
      ok: imageOk,
      ref: settings.image,
      id: imageId,
      idMatches: settings.imageDigest === "" || imageId === null ? null : imageId === settings.imageDigest,
      building: building?.id ?? null,
      fix: building
        ? `The image is being built (job ${building.id}).`
        : blackwell
          ? `Build it: POST /image/build. The official LlamaFactory image predates Blackwell GPUs (its torch stops at sm_90); this adds torch 2.10 for CUDA 12.8.`
          : `Build it (POST /image/build) or set image in the settings to a LlamaFactory image this GPU runs.`,
    },
    baseModel: { ok: isDir(settings.baseModelPath), path: settings.baseModelPath, fallbackId: settings.baseModelId, fix: "Set baseModelPath in the settings, or let the first job download baseModelId." },
    keyFile: {
      ok: isFile(settings.tiers.cheap.keyFile) && isFile(settings.tiers.strong.keyFile),
      path: settings.tiers.cheap.keyFile,
      fix: "Set the tiers' keyFile in the settings to the file holding the provider's key (mode 600).",
    },
    uv: { ok: env.uv !== null, path: env.uv, fix: "Install uv, or set uvPath in the settings." },
    package: {
      ok: env.packageDir !== null && pipeline,
      path: env.packageDir,
      pipeline,
      bundled: bundledData(env.packageDir) !== null,
      fix: "Set packageDir in the settings to the router-lab plugin's directory.",
    },
  };
  // A missing base model is not fatal (the Hub id is the fallback); everything else is.
  const ok = Object.entries(checks).every(([name, check]) => name === "baseModel" || check.ok);
  return { ok, checks };
}

function listRuns(ctx: Ctx, settings: Settings) {
  return ctx.store.read().runs.map((meta) => runView(meta, settings));
}

async function createRun(ctx: Ctx, settings: Settings, body: unknown) {
  const b = object(body);
  const from = choice(b.from, "from", ["bundled", "new"] as const, "bundled");
  const env = ctx.env(settings);
  if (from === "bundled") {
    const snapshot = bundledData(env.packageDir);
    if (snapshot === null)
      throw conflict("no_bundled_dataset", "This plugin package carries no bundled dataset", 'Build one: POST /runs {"from":"new"}.');
    const id = b.id === undefined ? BUNDLED_RUN : name(b.id, "id");
    materializeBundled(snapshot, runDir(settings, id));
    const meta = await ctx.store.update((state) => {
      const existing = state.runs.find((run) => run.id === id);
      if (existing) return existing;
      const created: RunMeta = { id, title: typeof b.title === "string" ? b.title.slice(0, 80) : "Bundled dataset v1", source: "bundled", createdAt: new Date().toISOString() };
      state.runs.push(created);
      return created;
    });
    return { status: 201, body: { run: runView(meta, settings) } };
  }
  const id = name(b.id ?? `run-${new Date().toISOString().slice(0, 10)}`, "id");
  const size = number(b.size, "size", 1500, { min: 10, max: 20000, integer: true });
  const seed = number(b.seed, "seed", 0, { min: 0, max: 2 ** 31, integer: true });
  const mix = b.mix === undefined || b.mix === null ? undefined : (object(b.mix, "mix") as Record<string, number>);
  const meta = await ctx.store.update((state) => {
    if (state.runs.some((run) => run.id === id))
      throw conflict("run_exists", `Run ${id} already exists`, "Pick another id, or keep working on that run.");
    const created: RunMeta = {
      id,
      title: typeof b.title === "string" ? b.title.slice(0, 80) : id,
      source: "new",
      createdAt: new Date().toISOString(),
      size,
      seed,
      ...(mix ? { mix } : {}),
    };
    state.runs.push(created);
    return created;
  });
  fs.mkdirSync(runDir(settings, id), { recursive: true });
  return { status: 201, body: { run: runView(meta, settings) } };
}

function planStep(ctx: Ctx, settings: Settings, meta: RunMeta, step: StepName, body: unknown, preview: boolean): Plan {
  const env = ctx.env(settings);
  const dir = runDir(settings, meta.id);
  requireInput(dir, step, meta);
  switch (step) {
    case "collect":
      return collectPlan(env, meta, body);
    case "answer":
      return answerPlan(env, meta, body);
    case "label":
      return labelPlan(env, meta, body);
    case "train": {
      const existing = checkpointViews(dir, []).map((c) => c.name);
      return trainPlan(env, meta, body, existing, preview);
    }
    case "predict":
      return predictPlan(env, meta, body);
    case "evaluate":
      return evaluatePlan(env, meta, body, preview);
  }
}

async function start(ctx: Ctx, plan: Plan): Promise<Job> {
  return plan.type === "process" ? ctx.runner.startProcess(plan.spec) : ctx.runner.startDocker(plan.spec);
}

async function startStep(ctx: Ctx, settings: Settings, run: string, step: StepName, body: unknown) {
  const meta = findRun(ctx.store.read(), run);
  const plan = planStep(ctx, settings, meta, step, body, false);
  if (plan.type === "docker") await requireImage(ctx, settings);
  const job = await start(ctx, plan);
  if (step === "train" && job.status === "running") {
    const args = job.args as { name: string; method: "full" | "lora" };
    writeCheckpointMeta(runDir(settings, run), { name: args.name, method: args.method, jobId: job.id, startedAt: job.startedAt, args: job.args });
  }
  return { status: job.status === "running" ? 202 : 500, body: { job: jobView(ctx.runner, job) } };
}

async function requireImage(ctx: Ctx, settings: Settings): Promise<void> {
  const image = await ctx.exec.run("docker", ["image", "inspect", "--format", "{{.Id}}", settings.image], { timeoutMs: 15_000 });
  if (image.code !== 0)
    throw conflict("image_missing", `The image ${settings.image} is not on this machine`, `Pull it first: docker pull ${settings.image}.`);
}

async function getJob(ctx: Ctx, id: string): Promise<Job> {
  await ctx.runner.reconcile();
  const job = ctx.store.read().jobs.find((item) => item.id === id);
  if (!job) throw notFound("no_job", `No job ${id}`, "GET /jobs lists the jobs.");
  return job;
}

function jobDetail(ctx: Ctx, settings: Settings, job: Job) {
  const view = jobView(ctx.runner, job);
  if (job.kind === "train") {
    const nameArg = (job.args as { name?: string }).name ?? "";
    return { ...view, train: readTrainerLog(path.join(runDir(settings, job.run), "checkpoints", nameArg, "trainer_log.jsonl")) };
  }
  return view;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function startDeploy(ctx: Ctx, settings: Settings, body: unknown) {
  const b = object(body);
  const run = name(b.run, "run");
  const checkpoint = name(b.checkpoint, "checkpoint");
  const threshold = number(b.threshold, "threshold", 0.5, { min: 0, max: 1 });
  const state = ctx.store.read();
  const meta = findRun(state, run);
  if (deploymentActive(state))
    throw conflict("deployed", "A router is already deployed", "Stop it first: POST /deploy/stop.");
  const env = ctx.env(settings);
  const apiP = apiPlan(env, meta, checkpoint);
  const gwP = gatewayPlan(env, meta, checkpoint, threshold);
  await requireImage(ctx, settings);
  const api = await start(ctx, apiP);
  if (api.status !== "running") return { status: 500, body: { error: api.error, api: jobView(ctx.runner, api) } };
  const gateway = await start(ctx, gwP);
  if (gateway.status !== "running") {
    await ctx.runner.abort(api.id);
    return { status: 500, body: { error: gateway.error, gateway: jobView(ctx.runner, gateway) } };
  }
  await ctx.store.update((s) => {
    s.deploy = {
      run,
      checkpoint,
      threshold,
      apiJob: api.id,
      gatewayJob: gateway.id,
      apiPort: settings.apiPort,
      gatewayPort: settings.gatewayPort,
      startedAt: new Date().toISOString(),
    };
  });
  return { status: 202, body: await deployStatus(ctx.runner, ctx.store, settings, ctx.fetch) };
}

async function stopDeploy(ctx: Ctx, settings: Settings) {
  const d = ctx.store.read().deploy;
  if (d) {
    for (const id of [d.gatewayJob, d.apiJob]) {
      const job = ctx.store.read().jobs.find((item) => item.id === id);
      if (job?.status === "running") await ctx.runner.abort(id);
    }
  }
  await ctx.store.update((s) => {
    s.deploy = null;
  });
  return { body: await deployStatus(ctx.runner, ctx.store, settings, ctx.fetch) };
}

async function replay(ctx: Ctx, settings: Settings, body: unknown) {
  const state = ctx.store.read();
  if (!state.deploy || !deploymentActive(state))
    throw conflict("not_deployed", "The router is not deployed", 'Deploy a checkpoint first: POST /deploy {"run","checkpoint"}.');
  const meta = findRun(state, state.deploy.run);
  const remaining = settings.liveBudgetCny - state.live.spentCny;
  const plan = replayPlan(ctx.env(settings), meta, body, remaining);
  const job = await start(ctx, plan);
  return { status: job.status === "running" ? 202 : 500, body: { job: jobView(ctx.runner, job) } };
}

type Handler = (ctx: Ctx, req: Request, params: string[], settings: Settings) => Promise<Response>;

const routes: [string, RegExp, Handler][] = [
  ["GET", /^\/overview$/, async (ctx, _req, _p, settings) => {
    await ctx.runner.reconcile();
    const state = ctx.store.read();
    const recent = state.jobs.slice(-60);
    return {
      body: {
        settings,
        runs: listRuns(ctx, settings),
        jobs: views(ctx, recent),
        deploy: state.deploy,
        live: { ...state.live, budgetCny: settings.liveBudgetCny },
        gpus: {
          train: state.jobs.find((j) => j.status === "running" && j.gpu === settings.trainGpu)?.id ?? null,
          serve: state.jobs.find((j) => j.status === "running" && j.gpu === settings.serveGpu)?.id ?? null,
        },
      },
    };
  }],
  ["GET", /^\/doctor$/, async (ctx, _req, _p, settings) => {
    await ctx.runner.reconcile();
    return { body: await doctor(ctx, settings) };
  }],
  ["POST", /^\/image\/build$/, async (ctx, _req, _p, settings) => {
    const job = await start(ctx, imagePlan(ctx.env(settings)));
    return { status: job.status === "running" ? 202 : 500, body: { job: jobView(ctx.runner, job) } };
  }],
  ["GET", /^\/settings$/, async (ctx, _req, _p, settings) => ({
    body: { settings, defaults: ctx.defaults, saved: ctx.store.read().settings, tierPresets: tierPresets() },
  })],
  ["PUT", /^\/settings$/, async (ctx, req) => {
    const saved = await ctx.store.update((state) => {
      const next = parseSettingsPatch(req.body, state.settings);
      const effective = effectiveSettings(next, ctx.defaults);
      if (effective.apiPort === effective.gatewayPort)
        throw badRequest("port_clash", "apiPort and gatewayPort must differ", "Pick two different ports.");
      state.settings = next;
      return next;
    });
    return { body: { settings: effectiveSettings(saved, ctx.defaults), defaults: ctx.defaults, saved } };
  }],
  ["GET", /^\/runs$/, async (ctx, _req, _p, settings) => ({ body: { runs: listRuns(ctx, settings) } })],
  ["POST", /^\/runs$/, async (ctx, req, _p, settings) => createRun(ctx, settings, req.body)],
  ["GET", /^\/runs\/([a-z0-9-]+)$/, async (ctx, _req, [run], settings) => {
    const meta = findRun(ctx.store.read(), run!);
    return { body: { run: runView(meta, settings), stats: datasetStats(runDir(settings, run!)) } };
  }],
  ["GET", /^\/runs\/([a-z0-9-]+)\/stats$/, async (ctx, _req, [run], settings) => {
    findRun(ctx.store.read(), run!);
    const stats = datasetStats(runDir(settings, run!));
    if (stats === null) throw notFound("no_stats", `Run ${run} has no labeled data yet`, `Label it first: POST /runs/${run}/steps/label.`);
    return { body: stats };
  }],
  ["GET", /^\/runs\/([a-z0-9-]+)\/checkpoints$/, async (ctx, _req, [run], settings) => {
    await ctx.runner.reconcile();
    findRun(ctx.store.read(), run!);
    return { body: { checkpoints: checkpointViews(runDir(settings, run!), ctx.store.read().jobs) } };
  }],
  ["GET", /^\/runs\/([a-z0-9-]+)\/metrics$/, async (ctx, _req, [run], settings) => {
    findRun(ctx.store.read(), run!);
    return { body: { metrics: metricNames(runDir(settings, run!)) } };
  }],
  ["GET", /^\/runs\/([a-z0-9-]+)\/metrics\/([a-z0-9][a-z0-9.-]*)$/, async (ctx, req, [run, metricsName], settings) => {
    findRun(ctx.store.read(), run!);
    // `<name>?split=val` reads `<name>.val`: what tuning may look at. A `.val` file is validation
    // numbers throughout (its "test" outcomes were the validation outcomes).
    const split = choice(req.query.split, "split", ["val", "test"] as const, metricsName!.endsWith(".val") ? "val" : "test");
    const base = metricsName!.replace(/\.val$/, "");
    const file = split === "val" ? `${base}.val` : base;
    const dir = runDir(settings, run!);
    const metrics = readMetrics(dir, file);
    const histogram = predictionHistogram(dir, predictionsOf(file), split);
    const summary = summarizeMetrics(metrics, split);
    return { body: { name: file, split, summary, histogram, operating: summary ? operatingCurve(summary) : null, metrics: { ...metrics, split } } };
  }],
  ["GET", /^\/runs\/([a-z0-9-]+)\/predictions\/([a-z0-9][a-z0-9.-]*)$/, async (ctx, _req, [run, ckpt], settings) => {
    findRun(ctx.store.read(), run!);
    const meta = readJson(path.join(runDir(settings, run!), "predictions", `${ckpt}.meta.json`));
    if (meta === null) throw notFound("no_predictions", `No predictions for ${ckpt}`, "Predict first.");
    return { body: meta };
  }],
  ["POST", /^\/runs\/([a-z0-9-]+)\/steps\/([a-z]+)\/preview$/, async (ctx, req, [run, step], settings) => {
    if (!STEPS.includes(step as StepName)) throw notFound("no_step", `No step ${step}`, `Steps: ${STEPS.join(", ")}.`);
    const meta = findRun(ctx.store.read(), run!);
    return { body: previewOf(planStep(ctx, settings, meta, step as StepName, req.body, true)) };
  }],
  ["POST", /^\/runs\/([a-z0-9-]+)\/steps\/([a-z]+)$/, async (ctx, req, [run, step], settings) => {
    if (!STEPS.includes(step as StepName)) throw notFound("no_step", `No step ${step}`, `Steps: ${STEPS.join(", ")}.`);
    return startStep(ctx, settings, run!, step as StepName, req.body);
  }],
  ["GET", /^\/jobs$/, async (ctx, req) => {
    await ctx.runner.reconcile();
    let jobs = ctx.store.read().jobs;
    if (req.query.run) jobs = jobs.filter((job) => job.run === req.query.run);
    if (req.query.kind) jobs = jobs.filter((job) => job.kind === req.query.kind);
    if (req.query.status) jobs = jobs.filter((job) => job.status === req.query.status);
    const limit = number(req.query.limit, "limit", 50, { min: 1, max: 300, integer: true });
    return { body: { jobs: views(ctx, jobs.slice(-limit)) } };
  }],
  ["GET", /^\/jobs\/([a-z0-9]+)$/, async (ctx, _req, [id], settings) => ({ body: { job: jobDetail(ctx, settings, await getJob(ctx, id!)) } })],
  ["GET", /^\/jobs\/([a-z0-9]+)\/wait$/, async (ctx, req, [id], settings) => {
    // Holds the request until the job ends or `timeout` seconds pass; the job itself never waits on this.
    const timeout = number(req.query.timeout, "timeout", 25, { min: 1, max: 55, integer: true });
    const until = Date.now() + timeout * 1000;
    let job = await getJob(ctx, id!);
    while (!TERMINAL.includes(job.status) && Date.now() < until) {
      await sleep(2000);
      job = await getJob(ctx, id!);
    }
    return { body: { job: jobDetail(ctx, settings, job) } };
  }],
  ["GET", /^\/jobs\/([a-z0-9]+)\/logs$/, async (ctx, req, [id]) => {
    await getJob(ctx, id!);
    const cursor = number(req.query.cursor, "cursor", -32768, { min: -1048576, max: Number.MAX_SAFE_INTEGER, integer: true });
    const stream = choice(req.query.stream, "stream", ["log", "events"] as const, "log");
    return { body: ctx.runner.logs(id!, cursor, stream) };
  }],
  ["GET", /^\/jobs\/([a-z0-9]+)\/loss$/, async (ctx, _req, [id], settings) => {
    const job = await getJob(ctx, id!);
    if (job.kind !== "train") throw badRequest("not_train", `Job ${id} is a ${job.kind} job`, "Ask a train job for its loss.");
    const nameArg = (job.args as { name?: string }).name ?? "";
    return { body: readTrainerLog(path.join(runDir(settings, job.run), "checkpoints", nameArg, "trainer_log.jsonl")) };
  }],
  ["POST", /^\/jobs\/([a-z0-9]+)\/abort$/, async (ctx, _req, [id]) => {
    const job = await ctx.runner.abort(id!);
    if (ctx.store.read().deploy && [ctx.store.read().deploy?.apiJob, ctx.store.read().deploy?.gatewayJob].includes(id!))
      await ctx.store.update((s) => {
        if (s.deploy && !deploymentActive(s)) s.deploy = null;
      });
    return { body: { job: jobView(ctx.runner, job) } };
  }],
  ["GET", /^\/deploy$/, async (ctx, _req, _p, settings) => {
    await ctx.runner.reconcile();
    return { body: await deployStatus(ctx.runner, ctx.store, settings, ctx.fetch) };
  }],
  ["POST", /^\/deploy$/, async (ctx, req, _p, settings) => {
    await ctx.runner.reconcile();
    return startDeploy(ctx, settings, req.body);
  }],
  ["POST", /^\/deploy\/stop$/, async (ctx, _req, _p, settings) => stopDeploy(ctx, settings)],
  ["POST", /^\/playground\/ask$/, async (ctx, req, _p, settings) => {
    await ctx.runner.reconcile();
    const question = text(object(req.body).question, "question", 8000);
    return { body: await ask(ctx.store, settings, ctx.fetch, question) };
  }],
  ["POST", /^\/playground\/replay$/, async (ctx, req, _p, settings) => {
    await ctx.runner.reconcile();
    return replay(ctx, settings, req.body);
  }],
];

export async function handle(ctx: Ctx, req: Request): Promise<Response> {
  try {
    const settings = settingsOf(ctx);
    let methodMismatch = false;
    for (const [method, pattern, handler] of routes) {
      const match = pattern.exec(req.path);
      if (!match) continue;
      if (method !== req.method) {
        methodMismatch = true;
        continue;
      }
      const res = await handler(ctx, req, match.slice(1), settings);
      return { status: res.status ?? 200, body: res.body ?? null };
    }
    if (methodMismatch)
      return { status: 405, body: { error: { code: "method_not_allowed", message: `${req.method} is not allowed on ${req.path}`, next: "See the route table in the router-lab Skill." } } };
    return { status: 404, body: { error: { code: "no_route", message: `No route ${req.method} ${req.path}`, next: "See the route table in the router-lab Skill." } } };
  } catch (error) {
    if (error instanceof ApiError) return { status: error.status, body: { error: error.body() } };
    return { status: 500, body: { error: asErrorBody(error) } };
  }
}
