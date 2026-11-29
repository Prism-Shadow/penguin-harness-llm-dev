/**
 * Each step of the loop turned into a job plan: validated arguments, then either a pipeline
 * process (collect, answer, label, evaluate, the gateway, a replay) or a LlamaFactory container
 * (train, predict, the router's API). A plan is what a step starts and what its preview shows.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { badRequest, conflict } from "./errors.js";
import { isDir, isFile, readJson } from "./files.js";
import type { DockerSpec, ProcessSpec } from "./jobs.js";
import { shQuote } from "./jobs.js";
import { answerArgv, collectArgv, evaluateArgv, labelArgv, serveArgv } from "./pipeline.js";
import type { DatasetNames, Method, Scheduler, TrainArgs } from "./recipes.js";
import { API_PORT_IN, datasetNames, DEFAULT_METHOD, dockerRunArgv, IN, predictYaml, scoreConfig, selectConfig, trainDefaults, trainYaml } from "./recipes.js";
import type { ModelRef } from "./recipes.js";
import type { RunMeta, Settings } from "./types.js";
import { balanceComment, trainingDataset } from "./balance.js";
import type { TargetSpec } from "./targets.js";
import { targetComment, targetOf } from "./targets.js";
import { BASE_IMAGE } from "./settings.js";
import { sameModel, tierPlan, tierProviders, tierSpec } from "./tiers.js";
import type { Upstream } from "./pipeline.js";
import { boolean, choice, name, number, object, optionalName } from "./validate.js";
import { predictionsFile, requireCheckpoint, runDir } from "./runs.js";
import { routerUrl } from "./deploy.js";

export interface Env {
  settings: Settings;
  /** The plugin package (pipeline/, tools/, data/), or null when it cannot be found. */
  packageDir: string | null;
  uv: string | null;
  cacheDir: string;
  uid: number;
  gid: number;
  /** The Docker CLI a process job runs (the image build); `docker` on PATH. */
  docker: string;
}

export type Plan = { type: "process"; spec: ProcessSpec } | { type: "docker"; spec: DockerSpec };

function pipelineDir(env: Env): string {
  const dir = env.packageDir === null ? null : path.join(env.packageDir, "pipeline");
  if (dir === null || !isFile(path.join(dir, "pyproject.toml")))
    throw conflict(
      "no_pipeline",
      "The pipeline package (pipeline/pyproject.toml) was not found",
      "Set packageDir in the settings to the router-lab plugin's directory.",
    );
  return dir;
}

/** The scorer script (`tools/score.py`), copied into each scoring container's job directory. */
function scorerScript(env: Env): string {
  const file = env.packageDir === null ? null : path.join(env.packageDir, "tools", "score.py");
  if (file === null || !isFile(file))
    throw conflict(
      "no_scorer",
      "The router's scorer (tools/score.py) was not found",
      "Set packageDir in the settings to the router-lab plugin's directory.",
    );
  return fs.readFileSync(file, "utf8");
}

/** How a prediction reads the router: the expected value over the labels, or greedy text. */
export type Readout = "expected" | "generate";

/** The predictions and metrics name of a checkpoint's readout: `<checkpoint>`, or `<checkpoint>.gen`. */
export const readoutName = (checkpoint: string, readout: Readout) => (readout === "generate" ? `${checkpoint}.gen` : checkpoint);

function uvOf(env: Env): string {
  if (env.uv === null)
    throw conflict("no_uv", "uv was not found", "Install uv (https://docs.astral.sh/uv/) or set uvPath in the settings.");
  return env.uv;
}

/** Hosts reached without the download proxy: the local servers and the TokenDance gateway. */
const NO_PROXY = "127.0.0.1,localhost,tokendance.space";

/** The environment a pipeline process gets: nothing of the server's own beyond PATH and HOME. */
export function processEnv(env: Env, extra: Record<string, string> = {}): Record<string, string> {
  const home = os.homedir();
  const pathDirs = [path.dirname(env.uv ?? "/usr/bin/uv"), path.join(home, ".local", "bin"), process.env.PATH ?? "/usr/bin:/bin"];
  const out: Record<string, string> = {
    PATH: pathDirs.join(":"),
    HOME: home,
    LANG: "C.UTF-8",
    LC_ALL: "C.UTF-8",
    PYTHONUNBUFFERED: "1",
    UV_PROJECT_ENVIRONMENT: path.join(env.cacheDir, "venv"),
    HF_HOME: env.settings.hfHome !== "" ? env.settings.hfHome : path.join(env.cacheDir, "hf"),
    NO_PROXY: NO_PROXY,
    no_proxy: NO_PROXY,
  };
  if (env.settings.hfEndpoint !== "") out.HF_ENDPOINT = env.settings.hfEndpoint;
  // uv fetches the pipeline's packages on first use: through the download proxy when one is set.
  // The local servers and the TokenDance gateway are always reached directly.
  return { ...out, ...downloadEnv(env), ...extra };
}

/** `uv run --project <pipeline> [--frozen] <argv…>` */
function uvRun(env: Env, argv: readonly string[]): { command: string; argv: string[] } {
  const project = pipelineDir(env);
  const frozen = isFile(path.join(project, "uv.lock")) ? ["--frozen"] : [];
  return { command: uvOf(env), argv: ["run", "--project", project, ...frozen, ...argv] };
}

function pipelineProcess(
  env: Env,
  kind: ProcessSpec["kind"],
  run: string,
  cwd: string,
  args: Record<string, unknown>,
  argv: readonly string[],
  extraEnv: Record<string, string> = {},
): Plan {
  const { command, argv: full } = uvRun(env, ["router-lab", ...argv]);
  return { type: "process", spec: { kind, run, args, command, argv: full, cwd, env: processEnv(env, extraEnv) } };
}

function downloadEnv(env: Env): Record<string, string> {
  const proxy = env.settings.downloadProxy;
  return proxy === "" ? {} : { HTTPS_PROXY: proxy, HTTP_PROXY: proxy, https_proxy: proxy, http_proxy: proxy };
}

function mixOf(value: unknown): Record<string, number> | undefined {
  if (value === undefined || value === null) return undefined;
  const mix = object(value, "mix");
  const out: Record<string, number> = {};
  for (const [source, weight] of Object.entries(mix)) {
    if (!/^[\w.-]{1,64}$/.test(source)) throw badRequest("invalid_mix", `Unknown source name ${source}`, "Use the source names stats.json lists.");
    out[source] = number(weight, `mix.${source}`, 0, { min: 0, max: 1000 });
  }
  return out;
}

export function collectPlan(env: Env, meta: RunMeta, body: unknown): Plan {
  const b = object(body);
  const size = number(b.size ?? meta.size, "size", 1500, { min: 10, max: 20000, integer: true });
  const seed = number(b.seed ?? meta.seed, "seed", 0, { min: 0, max: 2 ** 31, integer: true });
  const mix = mixOf(b.mix ?? meta.mix);
  const dir = runDir(env.settings, meta.id);
  return pipelineProcess(env, "collect", meta.id, dir, { size, seed, ...(mix ? { mix } : {}) }, collectArgv(dir, { size, seed, ...(mix ? { mix } : {}) }));
}

/** The providers the tiers call, each with its key file (which must be there) and base URL. */
function upstreams(env: Env): Upstream[] {
  const providers = tierProviders(env.settings.tiers);
  if ("clash" in providers)
    throw conflict(
      "tiers_provider_clash",
      `Both tiers use ${providers.clash} but name different base URLs or key files`,
      "Give the two tiers of one provider the same baseUrl and keyFile in the settings.",
    );
  for (const p of providers)
    if (!isFile(p.keyFile))
      throw conflict("missing_key_file", `The ${p.provider} key file is not there`, "Set the tiers' keyFile in the settings to the file that holds the key (mode 600).");
  return providers;
}

export function answerPlan(env: Env, meta: RunMeta, body: unknown): Plan {
  const b = object(body);
  const mode = choice(b.mode, "mode", ["pilot", "full"] as const, "full");
  const budgetCny = number(b.budgetCny, "budgetCny", env.settings.labelBudgetCny, { min: 0.01, max: env.settings.labelBudgetCny });
  // DeepSeek takes 32 concurrent requests comfortably; TokenDance allows 10 per key.
  const concurrency = number(b.concurrency, "concurrency", 16, { min: 1, max: 32, integer: true });
  // The plan follows the tiers: three cheap samples, one strong, each at its reasoning effort.
  if (b.plan !== undefined && (typeof b.plan !== "string" || !/^[\w.@/=-]+:\d+(,[\w.@/=-]+:\d+)*$/.test(b.plan)))
    throw badRequest("invalid_plan", "plan must look like model@effort:samples,model@effort:samples", "Leave plan out to follow the tiers in the settings.");
  const plan = typeof b.plan === "string" ? b.plan : tierPlan(env.settings.tiers);
  const maxTokens = b.maxTokens === undefined ? undefined : number(b.maxTokens, "maxTokens", 16384, { min: 256, max: 65536, integer: true });
  const redoTruncated = boolean(b.redoTruncated, "redoTruncated", false);
  const limit = mode === "pilot" ? number(b.limit, "limit", 150, { min: 1, max: 20000, integer: true }) : undefined;
  const providers = upstreams(env);
  const dir = runDir(env.settings, meta.id);
  const options = {
    budgetCny,
    concurrency,
    redoTruncated,
    providers,
    plan,
    ...(maxTokens !== undefined ? { maxTokens } : {}),
    ...(limit !== undefined ? { limit } : {}),
  };
  const { providers: _p, ...shown } = options;
  return pipelineProcess(env, "answer", meta.id, dir, { mode, ...shown }, answerArgv(dir, options));
}

export function labelPlan(env: Env, meta: RunMeta, body: unknown): Plan {
  const b = object(body);
  const valFrac = number(b.valFrac, "valFrac", 0.1, { min: 0.01, max: 0.5 });
  const testSize = number(b.testSize, "testSize", 300, { min: 10, max: 10000, integer: true });
  const seed = number(b.seed, "seed", 0, { min: 0, max: 2 ** 31, integer: true });
  const dir = runDir(env.settings, meta.id);
  return pipelineProcess(env, "label", meta.id, dir, { valFrac, testSize, seed }, labelArgv(dir, { valFrac, testSize, seed }));
}

function datasets(dir: string): { names: DatasetNames; info: Record<string, { file_name?: string }> } {
  const info = readJson<Record<string, { file_name?: string }>>(path.join(dir, "llamafactory", "dataset_info.json"));
  const names = info ? datasetNames(info) : null;
  if (!info || !names)
    throw conflict("missing_dataset", "The run's dataset_info.json declares no train split", "Label the run again.");
  return { names, info };
}

/** The base model: the folder on disk when it is there, else the Hub id (downloaded by the container). */
function baseModel(env: Env): { mount: string | null; ref: string } {
  return isDir(env.settings.baseModelPath)
    ? { mount: env.settings.baseModelPath, ref: IN.model }
    : { mount: null, ref: env.settings.baseModelId };
}

/**
 * What every container of a run shares. `needsBase`: the job loads the base model (training,
 * or a LoRA checkpoint, which is the base plus an adapter); a full checkpoint carries its own.
 */
function dockerCommon(env: Env, dir: string, needsBase: boolean) {
  const model = baseModel(env);
  return {
    image: env.settings.image,
    uid: env.uid,
    gid: env.gid,
    runDir: dir,
    modelPath: needsBase ? model.mount : null,
    download: needsBase && model.mount === null,
    hfHome: env.settings.hfHome !== "" ? env.settings.hfHome : path.join(env.cacheDir, "hf"),
    hfEndpoint: env.settings.hfEndpoint,
    proxy: env.settings.downloadProxy,
  };
}

export function parseTrainArgs(body: unknown, existing: readonly string[]): TrainArgs {
  const b = object(body);
  const method = choice(b.method, "method", ["full", "lora"] as const, DEFAULT_METHOD) as Method;
  const d = trainDefaults(method);
  let next = 1;
  while (existing.includes(`${method}-${next}`)) next++;
  const args: TrainArgs = {
    name: optionalName(b.name, "name") ?? `${method}-${next}`,
    method,
    learningRate: number(b.learningRate, "learningRate", d.learningRate, { min: 1e-7, max: 1e-2 }),
    epochs: number(b.epochs, "epochs", d.epochs, { min: 0.1, max: 50 }),
    batchSize: number(b.batchSize, "batchSize", d.batchSize, { min: 1, max: 256, integer: true }),
    gradAccum: number(b.gradAccum, "gradAccum", d.gradAccum, { min: 1, max: 256, integer: true }),
    cutoffLen: number(b.cutoffLen, "cutoffLen", d.cutoffLen, { min: 64, max: 8192, integer: true }),
    warmupRatio: number(b.warmupRatio, "warmupRatio", d.warmupRatio, { min: 0, max: 0.5 }),
    scheduler: choice(b.scheduler, "scheduler", ["cosine", "linear", "constant_with_warmup", "cosine_with_restarts"] as const, d.scheduler) as Scheduler,
    loraRank: number(b.loraRank, "loraRank", d.loraRank, { min: 1, max: 512, integer: true }),
    loraAlpha: number(b.loraAlpha, "loraAlpha", d.loraAlpha, { min: 1, max: 1024, integer: true }),
    loraDropout: number(b.loraDropout, "loraDropout", d.loraDropout, { min: 0, max: 0.9 }),
    weightDecay: number(b.weightDecay, "weightDecay", d.weightDecay, { min: 0, max: 1 }),
    maxGradNorm: number(b.maxGradNorm, "maxGradNorm", d.maxGradNorm, { min: 0, max: 100 }),
    loggingSteps: number(b.loggingSteps, "loggingSteps", d.loggingSteps, { min: 1, max: 1000, integer: true }),
    seed: number(b.seed, "seed", d.seed, { min: 0, max: 2 ** 31, integer: true }),
    evalOnVal: boolean(b.evalOnVal, "evalOnVal", d.evalOnVal),
    balance: choice(b.balance, "balance", ["none", "oversample"] as const, d.balance),
    balanceRatio: number(b.balanceRatio, "balanceRatio", d.balanceRatio, { min: 0.05, max: 1 }),
    target: choice(b.target, "target", ["strings", "count", "binary"] as const, d.target),
    binaryCut: number(b.binaryCut, "binaryCut", d.binaryCut, { min: 1, max: 2, integer: true }) as 1 | 2,
  };
  return args;
}

export function trainPlan(env: Env, meta: RunMeta, body: unknown, existing: readonly string[], preview = false): Plan {
  const args = parseTrainArgs(body, existing);
  const dir = runDir(env.settings, meta.id);
  if (!preview && fs.existsSync(path.join(dir, "checkpoints", args.name)))
    throw conflict("checkpoint_exists", `Checkpoint ${args.name} already exists`, "Pick another name, or leave name out for the next free one.");
  const { names, info } = datasets(dir);
  const model = baseModel(env);
  // Another target or rare labels repeated: the run trains on its own copy of the training split
  // (and, for another target, validates on a copy with its answers rewritten), written into the
  // run when the job starts (a preview only counts it); the run's own splits stay as they are.
  const target: TargetSpec = { target: args.target, binaryCut: args.binaryCut };
  const derived =
    args.balance === "oversample" || target.target !== "strings"
      ? trainingDataset(dir, info, names, { ratio: args.balance === "oversample" ? args.balanceRatio : null, target }, !preview)
      : null;
  const trainFile = path.join(dir, "llamafactory", info[names.train]?.file_name ?? `${names.train}.json`);
  const rows = derived ? derived.rowsAfter : (readJson<unknown[]>(trainFile) ?? []).length;
  const yaml = derived
    ? targetComment(target) + balanceComment(derived, names.train) + trainYaml(args, { ...names, train: derived.dataset, val: derived.val?.dataset ?? names.val }, model.ref, rows)
    : trainYaml(args, names, model.ref, rows);
  const selecting =
    args.evalOnVal && names.val !== null
      ? selectConfig({ method: args.method, dir: `${IN.run}/checkpoints/${args.name}`, base: model.ref }, info[names.val]?.file_name ?? `${names.val}.json`, target)
      : null;
  return {
    type: "docker",
    spec: {
      kind: "train",
      run: meta.id,
      args: derived
        ? {
            ...args,
            dataset: derived.dataset,
            rows: derived.rowsAfter,
            ...(derived.ratio !== null ? { repeated: Object.fromEntries(derived.byLabel.map((l) => [l.label, l.repeated])) } : {}),
          }
        : { ...args },
      gpu: env.settings.trainGpu,
      files: selecting ? { "train.yaml": yaml, "score.py": scorerScript(env), "select.json": selecting } : { "train.yaml": yaml },
      docker: {
        ...dockerCommon(env, dir, true),
        // After training, the checkpoint kept is the one with the best validation AUC.
        script: `llamafactory-cli train ${IN.job}/train.yaml${selecting ? ` && python ${IN.job}/score.py select --config ${IN.job}/select.json` : ""}`,
      },
    },
  };
}

export function predictPlan(env: Env, meta: RunMeta, body: unknown): Plan {
  const b = object(body);
  const checkpoint = name(b.checkpoint, "checkpoint");
  const batchSize = number(b.batchSize, "batchSize", 16, { min: 1, max: 512, integer: true });
  const dir = runDir(env.settings, meta.id);
  const ckpt = requireCheckpoint(dir, checkpoint);
  const { names, info } = datasets(dir);
  if (names.val === null || names.test === null)
    throw conflict("missing_split", "The run's dataset declares no val or no test split", "Label the run again.");
  const mode = choice(b.mode, "mode", ["expected", "generate"] as const, "expected") as Readout;
  const ref: ModelRef = { method: ckpt.method, dir: `${IN.run}/checkpoints/${checkpoint}`, base: baseModel(env).ref };
  const valFile = info[names.val]?.file_name ?? `${names.val}.json`;
  const testFile = info[names.test]?.file_name ?? `${names.test}.json`;
  // The score is the expected value over the label strings by teacher forcing (tools/score.py);
  // greedy generation stays available for comparison.
  const files: Record<string, string> =
    mode === "expected"
      ? {
          "score.py": scorerScript(env),
          "score.json": scoreConfig(
            ref,
            {
              predict: [
                { in: `${IN.run}/llamafactory/${valFile}`, out: `${IN.job}/val/scores.jsonl` },
                { in: `${IN.run}/llamafactory/${testFile}`, out: `${IN.job}/test/scores.jsonl` },
              ],
            },
            targetOf(ckpt.args),
          ),
        }
      : {
          "predict-val.yaml": predictYaml(ref, names.val, `${IN.job}/val`, batchSize),
          "predict-test.yaml": predictYaml(ref, names.test, `${IN.job}/test`, batchSize),
        };
  const script =
    mode === "expected"
      ? `python ${IN.job}/score.py predict --config ${IN.job}/score.json`
      : `llamafactory-cli train ${IN.job}/predict-val.yaml && llamafactory-cli train ${IN.job}/predict-test.yaml`;
  return {
    type: "docker",
    spec: {
      kind: "predict",
      run: meta.id,
      args: { checkpoint, mode, ...(mode === "generate" ? { batchSize } : {}), method: ckpt.method, target: targetOf(ckpt.args).target, valFile, testFile },
      gpu: env.settings.trainGpu,
      files,
      docker: { ...dockerCommon(env, dir, ckpt.method === "lora"), script },
    },
  };
}

/** How much accuracy below always-strong a threshold tuned on validation may give up: 1 point. */
export const DEFAULT_MAX_ACC_DROP = 0.01;

/**
 * The metrics file an evaluation writes: `<checkpoint>` for the test split, `<checkpoint>.val`
 * for validation, with `.t<threshold>` before the split suffix when the threshold is fixed, or
 * `.d<points>` when it is tuned under another accuracy drop than the default.
 */
export function metricsName(checkpoint: string, split: "val" | "test", threshold?: number, maxAccDrop = DEFAULT_MAX_ACC_DROP): string {
  const tuning =
    threshold !== undefined
      ? `.t${threshold.toFixed(2)}`
      : Math.abs(maxAccDrop - DEFAULT_MAX_ACC_DROP) > 1e-9
        ? `.d${(maxAccDrop * 100).toFixed(1)}`
        : "";
  return `${checkpoint}${tuning}${split === "val" ? ".val" : ""}`;
}

/**
 * A run directory as `router-lab evaluate` reads it, whose test outcomes are the validation
 * outcomes: evaluating it reports validation metrics, and no test number is computed at all.
 */
function valView(env: Env, dir: string, run: string, write: boolean): string {
  const source = path.join(dir, "outcomes_val.jsonl");
  if (!isFile(source))
    throw conflict("missing_val_outcomes", "This run has no validation outcomes", "Label the run with a validation fraction above 0.");
  const view = path.join(env.cacheDir, "val-views", run);
  if (write) {
    fs.mkdirSync(view, { recursive: true });
    fs.copyFileSync(source, path.join(view, "outcomes_test.jsonl"));
    fs.copyFileSync(source, path.join(view, "outcomes_val.jsonl"));
  }
  return view;
}

export function evaluatePlan(env: Env, meta: RunMeta, body: unknown, preview = false): Plan {
  const b = object(body);
  const checkpoint = name(b.checkpoint, "checkpoint");
  const split = choice(b.split, "split", ["val", "test"] as const, "val");
  const tuneOnVal = boolean(b.tuneOnVal, "tuneOnVal", b.threshold === undefined);
  const threshold = tuneOnVal ? undefined : number(b.threshold, "threshold", 0.5, { min: 0, max: 1 });
  // The tuned threshold is the cheapest whose validation accuracy is within this of always-strong,
  // so the router cannot win by sending everything to the cheap tier at a large accuracy loss.
  const maxAccDrop = tuneOnVal ? number(b.maxAccDrop, "maxAccDrop", DEFAULT_MAX_ACC_DROP, { min: 0, max: 1 }) : undefined;
  const readout = choice(b.readout, "readout", ["expected", "generate"] as const, "expected") as Readout;
  const dir = runDir(env.settings, meta.id);
  const base = readoutName(checkpoint, readout);
  const predictions = predictionsFile(dir, base);
  if (!isFile(predictions))
    throw conflict(
      "missing_predictions",
      `Checkpoint ${checkpoint} has no ${readout === "generate" ? "greedy " : ""}predictions`,
      `Predict first: POST /runs/${meta.id}/steps/predict {"checkpoint":"${checkpoint}"${readout === "generate" ? ',"mode":"generate"' : ""}}.`,
    );
  const metrics = metricsName(base, split, threshold, maxAccDrop);
  const out = path.join(dir, "metrics", `${metrics}.json`);
  const evalRun = split === "val" ? valView(env, dir, meta.id, !preview) : dir;
  return pipelineProcess(
    env,
    "evaluate",
    meta.id,
    dir,
    { checkpoint, readout, split, tuneOnVal, ...(threshold !== undefined ? { threshold } : { maxAccDrop }), metrics },
    evaluateArgv(evalRun, { predictions, out, tuneOnVal, ...(threshold !== undefined ? { threshold } : { maxAccDrop }) }),
  );
}

export function apiPlan(env: Env, meta: RunMeta, checkpoint: string): Plan {
  const dir = runDir(env.settings, meta.id);
  const ckpt = requireCheckpoint(dir, checkpoint);
  return {
    type: "docker",
    spec: {
      kind: "api",
      run: meta.id,
      args: { checkpoint, method: ckpt.method },
      gpu: env.settings.serveGpu,
      // The router's server scores by expected value too, in the OpenAI shape the gateway reads.
      files: {
        "score.py": scorerScript(env),
        "score.json": scoreConfig({ method: ckpt.method, dir: `${IN.run}/checkpoints/${checkpoint}`, base: baseModel(env).ref }, { port: API_PORT_IN }, targetOf(ckpt.args)),
      },
      docker: {
        ...dockerCommon(env, dir, ckpt.method === "lora"),
        publish: env.settings.apiPort,
        script: `python ${IN.job}/score.py serve --config ${IN.job}/score.json`,
      },
    },
  };
}

export function gatewayPlan(env: Env, meta: RunMeta, checkpoint: string, threshold: number): Plan {
  const providers = upstreams(env);
  const { cheap, strong } = env.settings.tiers;
  // What answering at the strong tier costs against the cheap tier on the same questions, as the
  // run's labels measured it: the gateway's estimate of what a cheap answer would have cost.
  const stats = readJson<Record<string, unknown>>(path.join(runDir(env.settings, meta.id), "stats.json"));
  // Only between two efforts of one model; two models are each priced from their own table.
  const ratio =
    sameModel(env.settings.tiers) && typeof stats?.strong_to_cheap_cost_ratio === "number" && stats.strong_to_cheap_cost_ratio > 0
      ? stats.strong_to_cheap_cost_ratio
      : undefined;
  return pipelineProcess(
    env,
    "serve",
    meta.id,
    env.cacheDir,
    { checkpoint, threshold, port: env.settings.gatewayPort, cheap: tierSpec(cheap), strong: tierSpec(strong), ...(ratio !== undefined ? { strongCostRatio: ratio } : {}) },
    serveArgv({
      port: env.settings.gatewayPort,
      routerUrl: routerUrl(env.settings.apiPort),
      threshold,
      providers,
      cheap: tierSpec(cheap),
      strong: tierSpec(strong),
      ...(ratio !== undefined ? { strongCostRatio: ratio } : {}),
    }),
  );
}

/** A live replay of test questions through the gateway, inside what is left of the live budget. */
export function replayPlan(env: Env, meta: RunMeta, body: unknown, remainingCny: number): Plan {
  const b = object(body);
  const n = number(b.n, "n", 10, { min: 1, max: 300, integer: true });
  const seed = number(b.seed, "seed", 0, { min: 0, max: 2 ** 31, integer: true });
  if (remainingCny <= 0)
    throw conflict("live_budget", "The live-test budget is spent", "Raise liveBudgetCny in the settings to replay more.");
  const tool = env.packageDir === null ? null : path.join(env.packageDir, "tools", "replay.py");
  if (tool === null || !isFile(tool))
    throw conflict("no_replay_tool", "tools/replay.py was not found in the plugin package", "Set packageDir in the settings.");
  const dir = runDir(env.settings, meta.id);
  const strong = env.settings.tiers.strong;
  const { command, argv } = uvRun(env, [
    "python",
    tool,
    "--run",
    dir,
    "--gateway",
    `http://127.0.0.1:${env.settings.gatewayPort}`,
    "--n",
    String(n),
    "--seed",
    String(seed),
    "--budget-cny",
    remainingCny.toFixed(4),
    // The worst case of a request is priced at the strong tier's list price.
    "--price-in",
    String(strong.prices.inputMiss),
    "--price-out",
    String(strong.prices.output),
    "--strong-spec",
    tierSpec(strong),
  ]);
  return { type: "process", spec: { kind: "replay", run: meta.id, args: { n, seed, budgetCny: Number(remainingCny.toFixed(4)) }, command, argv, cwd: dir, env: processEnv(env) } };
}

/**
 * Builds the LlamaFactory image from the package's `docker/Dockerfile` (the official image plus a
 * torch for Blackwell GPUs). With a download proxy the build uses the host network so the proxy on
 * 127.0.0.1 is reachable from the build, and passes it as the predefined proxy build args, which
 * Docker keeps out of the image.
 */
export function imagePlan(env: Env): Plan {
  const context = env.packageDir === null ? null : path.join(env.packageDir, "docker");
  if (context === null || !isFile(path.join(context, "Dockerfile")))
    throw conflict("no_dockerfile", "docker/Dockerfile was not found in the plugin package", "Set packageDir in the settings.");
  const proxy = env.settings.downloadProxy;
  const argv = [
    "build",
    "-t",
    env.settings.image,
    "--build-arg",
    `BASE_IMAGE=${BASE_IMAGE}`,
    ...(proxy !== "" ? ["--network", "host", "--build-arg", `HTTPS_PROXY=${proxy}`, "--build-arg", `HTTP_PROXY=${proxy}`] : []),
    context,
  ];
  return {
    type: "process",
    spec: { kind: "image", run: "image", args: { image: env.settings.image, base: BASE_IMAGE }, command: env.docker, argv, cwd: env.cacheDir, env: processEnv(env) },
  };
}

/** What a plan would run, as text: the command line and the files it writes first. */
export function previewOf(plan: Plan): { command: string; files: Record<string, string> } {
  if (plan.type === "process") {
    const { command, argv } = plan.spec;
    return { command: [command, ...argv].map((w) => (/^[\w./:=@,+-]+$/.test(w) ? w : shQuote(w))).join(" "), files: {} };
  }
  const { spec } = plan;
  const argv = dockerRunArgv({
    ...spec.docker,
    name: `router-lab-${spec.kind}-${spec.run}-<job>`,
    jobDir: "<job dir>",
    gpu: spec.gpu,
    labels: {},
  });
  return {
    command: `docker ${argv.map((w) => (/^[\w./:=@,+-]+$/.test(w) ? w : shQuote(w))).join(" ")}`,
    files: spec.files,
  };
}
