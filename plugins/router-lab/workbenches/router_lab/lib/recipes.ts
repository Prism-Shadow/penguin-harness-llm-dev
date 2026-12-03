/**
 * LlamaFactory in its official Docker image: the train YAML, the prediction and serving
 * commands, and the `docker run` argument list every GPU job starts with. Paths inside the
 * container are fixed; the host paths behind them are mounts:
 *
 *   /models/base   the base model (read-only)
 *   /work/run      the run directory: llamafactory/ (the dataset), checkpoints/, predictions/
 *   /work/job      the job's own directory: its YAML, log.txt and exit
 *   /hf            the Hugging Face cache, only when the base model is fetched by id
 *
 * The container runs as the server's own user, so nothing it writes is root's.
 */
import path from "node:path";
import type { Balance } from "./balance.js";
import type { Target, TargetSpec } from "./targets.js";
import { targetLabels } from "./targets.js";
import { isBalancedName } from "./balance.js";

export const IN = { model: "/models/base", run: "/work/run", job: "/work/job", hf: "/hf" } as const;

/** The template and the switch that keep Qwen3.5 from thinking before its one-number answer. */
export const TEMPLATE = "qwen3_5";

export type Method = "full" | "lora";
export type Scheduler = "cosine" | "linear" | "constant_with_warmup" | "cosine_with_restarts";

export interface TrainArgs {
  name: string;
  method: Method;
  learningRate: number;
  epochs: number;
  batchSize: number;
  gradAccum: number;
  cutoffLen: number;
  warmupRatio: number;
  scheduler: Scheduler;
  // the advanced fold
  loraRank: number;
  loraAlpha: number;
  loraDropout: number;
  weightDecay: number;
  maxGradNorm: number;
  loggingSteps: number;
  seed: number;
  evalOnVal: boolean;
  /** `oversample`: train on a copy of the training split with rare labels repeated (lib/balance.ts). */
  balance: Balance;
  /** With `oversample`, each label is brought up to this share of the most common label's count. */
  balanceRatio: number;
  /** What the router is trained to answer (lib/targets.ts). */
  target: Target;
  /** For the binary target: how many of the cheap tier's three samples must be wrong for "1". */
  binaryCut: 1 | 2;
}

/** The method a POST without one trains with: LoRA, the best on validation in the v1.1 sweep. */
export const DEFAULT_METHOD: Method = "lora";

/**
 * The defaults the Train tab opens with and a POST without a field takes. The baseline — LoRA at
 * rank 64, learning rate 5e-5, 5 epochs, the binary target at a cut of 1 — had the best
 * validation AUC in a sweep over the target, method, LoRA rank, learning rate, epochs and label
 * balancing on dataset v1.1; a full fine-tune keeps learning rate 1e-5 and 3 epochs.
 */
export function trainDefaults(method: Method): Omit<TrainArgs, "name"> {
  return {
    method,
    learningRate: method === "full" ? 1e-5 : 5e-5,
    epochs: method === "full" ? 3 : 5,
    // Qwen3.5's 248k-token vocabulary makes the logits the memory peak: 2 × 8 is an effective
    // batch of 16 with room on a 32 GB card at a 2048 cutoff; a batch of 16 runs out of memory
    // and one of 4 reaches the card's limit.
    batchSize: 2,
    gradAccum: 8,
    cutoffLen: 2048,
    warmupRatio: 0.1,
    scheduler: "cosine",
    loraRank: 64,
    loraAlpha: 128,
    loraDropout: 0.05,
    weightDecay: 0,
    maxGradNorm: 1,
    loggingSteps: 5,
    seed: 42,
    evalOnVal: true,
    balance: "none",
    balanceRatio: 1,
    target: "binary",
    binaryCut: 1,
  };
}

/** The dataset names the run's `llamafactory/dataset_info.json` declares, by split. */
export interface DatasetNames {
  train: string;
  val: string | null;
  test: string | null;
}

export function datasetNames(info: Record<string, unknown>): DatasetNames | null {
  // A balanced copy of the training split is not a split of its own.
  const keys = Object.keys(info).filter((key) => !isBalancedName(key));
  const find = (needle: string) => keys.find((key) => key.toLowerCase().includes(needle)) ?? null;
  const train = find("train");
  if (train === null) return null;
  return { train, val: find("val"), test: find("test") };
}

/**
 * A number as YAML 1.1 (PyYAML, which LlamaFactory reads its config with) parses it as a float:
 * an exponent needs a dot in the mantissa, so 1e-5 is written 1.0e-5.
 */
export function yamlNumber(value: number): string {
  if (Number.isInteger(value) || Math.abs(value) >= 1e-3) return String(value);
  const [mantissa, exponent] = value.toExponential().split("e") as [string, string];
  return `${mantissa.includes(".") ? mantissa : `${mantissa}.0`}e${exponent}`;
}

/** A YAML scalar: numbers and booleans as they are, strings quoted when YAML would misread them. */
function scalar(value: string | number | boolean): string {
  if (typeof value === "number") return yamlNumber(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  return /^[\w./:-]+$/.test(value) && !/^(true|false|null|yes|no|on|off|[\d.e+-]+)$/i.test(value)
    ? value
    : JSON.stringify(value);
}

export function toYaml(sections: readonly [string, Record<string, string | number | boolean>][]): string {
  const out: string[] = [];
  for (const [title, fields] of sections) {
    out.push(`### ${title}`);
    for (const [key, value] of Object.entries(fields)) out.push(`${key}: ${scalar(value)}`);
    out.push("");
  }
  return out.join("\n");
}

/** Where a checkpoint's files land inside the run directory. */
export const checkpointDir = (runDir: string, name: string) => path.join(runDir, "checkpoints", name);

/**
 * How often a run with a validation split is evaluated and saved: every half epoch, so the best
 * checkpoint by validation loss can be kept rather than the last.
 */
export function evalSteps(trainRows: number, a: Pick<TrainArgs, "batchSize" | "gradAccum">): number {
  const perEpoch = Math.max(1, Math.ceil(trainRows / (a.batchSize * a.gradAccum)));
  return Math.max(1, Math.ceil(perEpoch / 2));
}

/** How many half-epoch checkpoints a run saves: every one, up to a dozen. */
export function savedCheckpoints(trainRows: number, a: Pick<TrainArgs, "batchSize" | "gradAccum" | "epochs">): number {
  const total = Math.ceil(Math.max(1, Math.ceil(trainRows / (a.batchSize * a.gradAccum))) * a.epochs);
  return Math.min(12, Math.max(1, Math.ceil(total / evalSteps(trainRows, a))));
}

/**
 * The train YAML. With a validation split (and `evalOnVal`), the validation loss is computed and
 * a checkpoint saved every half epoch, and every one is kept: after training, the scorer keeps the
 * one with the best validation AUC (`score.py select`). `trainRows`: the rows trained on.
 */
export function trainYaml(a: TrainArgs, data: DatasetNames, model: string, trainRows: number): string {
  const best = a.evalOnVal && data.val !== null;
  const every = evalSteps(trainRows, a);
  const lora: Record<string, string | number | boolean> =
    a.method === "lora"
      ? { lora_rank: a.loraRank, lora_alpha: a.loraAlpha, lora_dropout: a.loraDropout, lora_target: "all" }
      : {};
  const evaluate: Record<string, string | number | boolean> = best
    ? { eval_dataset: data.val!, per_device_eval_batch_size: a.batchSize, eval_strategy: "steps", eval_steps: every }
    : {};
  const saving: Record<string, string | number | boolean> = best
    ? { save_strategy: "steps", save_steps: every, save_total_limit: savedCheckpoints(trainRows, a) }
    : { save_strategy: "epoch", save_total_limit: 1 };
  return toYaml([
    ["model", { model_name_or_path: model, trust_remote_code: false }],
    // Qwen3.5 is image-text-to-text: the vision tower stays frozen, only the language model learns.
    ["method", { stage: "sft", do_train: true, finetuning_type: a.method, freeze_vision_tower: true, ...lora }],
    [
      "dataset",
      {
        dataset_dir: `${IN.run}/llamafactory`,
        dataset: data.train,
        template: TEMPLATE,
        enable_thinking: false,
        cutoff_len: a.cutoffLen,
        overwrite_cache: true,
        preprocessing_num_workers: 4,
        dataloader_num_workers: 2,
      },
    ],
    [
      "output",
      {
        output_dir: `${IN.run}/checkpoints/${a.name}`,
        logging_steps: a.loggingSteps,
        ...saving,
        save_only_model: true,
        plot_loss: true,
        overwrite_output_dir: true,
        report_to: "none",
      },
    ],
    [
      "train",
      {
        per_device_train_batch_size: a.batchSize,
        gradient_accumulation_steps: a.gradAccum,
        learning_rate: a.learningRate,
        num_train_epochs: a.epochs,
        lr_scheduler_type: a.scheduler,
        warmup_ratio: a.warmupRatio,
        weight_decay: a.weightDecay,
        max_grad_norm: a.maxGradNorm,
        bf16: true,
        seed: a.seed,
        ddp_timeout: 180000000,
      },
    ],
    ["eval", evaluate],
  ]);
}

/** How a checkpoint is loaded for prediction and serving: a full model, or the base plus an adapter. */
export interface ModelRef {
  method: Method;
  /** The checkpoint's directory inside the container (`/work/run/checkpoints/<name>`). */
  dir: string;
  /** The base model a LoRA adapter goes on: /models/base, or its Hub id. */
  base: string;
}

function modelArgs(ref: ModelRef): Record<string, string | number | boolean> {
  return ref.method === "lora"
    ? { model_name_or_path: ref.base, adapter_name_or_path: ref.dir }
    : { model_name_or_path: ref.dir };
}

/**
 * Greedy prediction over one split with `do_predict` (`mode: "generate"`, kept for comparison with
 * the expected-value score): at most 8 new tokens, thinking off. Its
 * `generated_predictions.jsonl` has no ids; row i is row i of the split's file.
 */
export function predictYaml(ref: ModelRef, dataset: string, outDir: string, batchSize: number): string {
  return toYaml([
    ["model", { ...modelArgs(ref), trust_remote_code: false }],
    ["method", { stage: "sft", do_predict: true, finetuning_type: ref.method, predict_with_generate: true }],
    [
      "dataset",
      {
        dataset_dir: `${IN.run}/llamafactory`,
        eval_dataset: dataset,
        template: TEMPLATE,
        enable_thinking: false,
        // Questions run to about 1,500 tokens: room for the longest without truncation.
        cutoff_len: 2048,
        max_new_tokens: 8,
        do_sample: false,
        overwrite_cache: true,
        preprocessing_num_workers: 4,
      },
    ],
    ["output", { output_dir: outDir, overwrite_output_dir: true, report_to: "none" }],
    ["eval", { per_device_eval_batch_size: batchSize, bf16: true }],
  ]);
}

export { LABELS } from "./targets.js";

/** The context the scorer cuts a prompt to, as prediction and training do. */
const SCORE_CUTOFF = 2048;

/**
 * The scorer's config (`tools/score.py`): the checkpoint as LlamaFactory loads it, the template,
 * the labels, and either the dataset files to score or the port to serve on.
 */
export function scoreConfig(ref: ModelRef, job: { predict: { in: string; out: string }[] } | { port: number }, target: TargetSpec = STRINGS): string {
  return `${JSON.stringify({ model: { ...modelArgs(ref), finetuning_type: ref.method }, template: TEMPLATE, cutoff_len: SCORE_CUTOFF, ...labelsOf(target), ...job }, null, 2)}\n`;
}

const STRINGS: TargetSpec = { target: "strings", binaryCut: 1 };

/** The scorer's labels, their values, and whether only the first answer token is scored. */
function labelsOf(target: TargetSpec) {
  const t = targetLabels(target);
  return { labels: t.labels, values: t.values, first_token: t.firstToken };
}

/**
 * The checkpoint selection's config (`score.py select`): the run's output directory, whose
 * half-epoch checkpoints are scored on the validation split against its outcomes.
 */
export function selectConfig(ref: ModelRef, valFile: string, target: TargetSpec = STRINGS): string {
  return `${JSON.stringify(
    {
      model: { ...modelArgs(ref), finetuning_type: ref.method },
      template: TEMPLATE,
      cutoff_len: SCORE_CUTOFF,
      ...labelsOf(target),
      output_dir: ref.dir,
      val: `${IN.run}/llamafactory/${valFile}`,
      outcomes: `${IN.run}/outcomes_val.jsonl`,
    },
    null,
    2,
  )}\n`;
}

/** The port the router's server listens on inside the container. */
export const API_PORT_IN = 8000;

export interface DockerJob {
  name: string;
  image: string;
  gpu: number;
  uid: number;
  gid: number;
  runDir: string;
  jobDir: string;
  /** The base model's host path, mounted at /models/base; null when the job needs none on disk. */
  modelPath: string | null;
  /** Whether the container may download (the base model by its Hub id): mounts the HF cache. */
  download: boolean;
  hfHome: string;
  hfEndpoint: string;
  /** A proxy for the one container that may download (a base model fetched by id). */
  proxy: string;
  /** The shell line the container runs; its output goes to /work/job/log.txt. */
  script: string;
  /** Publish the API port on 127.0.0.1:<port>. */
  publish?: number;
  labels: Record<string, string>;
}

/**
 * `docker run -d …` for a job: GPU, user, mounts, env and the command. No secret is ever part
 * of it — nothing LlamaFactory runs here needs the TokenDance key.
 */
export function dockerRunArgv(job: DockerJob): string[] {
  const argv = [
    "run",
    "-d",
    "--name",
    job.name,
    "--gpus",
    `device=${job.gpu}`,
    "--user",
    `${job.uid}:${job.gid}`,
    "--ipc=host",
    // The server's uid has no passwd entry in the image: torch needs USER and LOGNAME then.
    "-e",
    `HOME=${IN.job}/home`,
    "-e",
    "USER=lf",
    "-e",
    "LOGNAME=lf",
    "-e",
    "MPLCONFIGDIR=/tmp",
    "-e",
    "PYTHONUNBUFFERED=1",
    "-e",
    "DISABLE_VERSION_CHECK=1",
    "-e",
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    "-e",
    `HF_HUB_OFFLINE=${job.download ? "0" : "1"}`,
    "-e",
    `TRANSFORMERS_OFFLINE=${job.download ? "0" : "1"}`,
    "-v",
    `${job.runDir}:${IN.run}`,
    "-v",
    `${job.jobDir}:${IN.job}`,
    "-w",
    IN.job,
  ];
  if (job.modelPath !== null) argv.push("-v", `${job.modelPath}:${IN.model}:ro`);
  if (job.download) {
    argv.push("-v", `${job.hfHome}:${IN.hf}`, "-e", `HF_HOME=${IN.hf}`);
    if (job.hfEndpoint !== "") argv.push("-e", `HF_ENDPOINT=${job.hfEndpoint}`);
    if (job.proxy !== "") argv.push("-e", `HTTPS_PROXY=${job.proxy}`, "-e", `HTTP_PROXY=${job.proxy}`);
  }
  if (job.publish !== undefined) argv.push("-p", `127.0.0.1:${job.publish}:${API_PORT_IN}`, "-e", `API_PORT=${API_PORT_IN}`);
  for (const [key, value] of Object.entries(job.labels)) argv.push("--label", `${key}=${value}`);
  argv.push("--entrypoint", "/bin/sh", job.image, "-c", `${job.script} > ${IN.job}/log.txt 2>&1; echo $? > ${IN.job}/exit`);
  return argv;
}

/** The container name a job runs as: `router-lab-<kind>-<run>-<job>`. */
export function containerName(kind: string, run: string, jobId: string): string {
  return `router-lab-${kind}-${run}-${jobId}`;
}
