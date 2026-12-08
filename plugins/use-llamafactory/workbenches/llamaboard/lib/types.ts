/**
 * What the handler answers. The pages keep their own copy (ui/types.ts): a page may not import
 * a file outside ui/, so a change here is made there too.
 */

/**
 * A run's state:
 * - `queued`: started from the workbench and waiting for its GPUs;
 * - `running`: its process is alive, or (a run the workbench did not start) LlamaFactory wrote
 *   to it recently and it has no results yet;
 * - `done`: a results file newer than the trainer log, or an exit marker of status 0;
 * - `failed`: the log ends in an error, or an exit marker of another status;
 * - `stopped`: stopped from the workbench, or its process went away with neither results nor an
 *   error (for a run the workbench did not start: nothing written for a while).
 */
export type RunStatus = "queued" | "running" | "done" | "failed" | "stopped";

/** What a failure's error line says, in a word the page turns into a sentence. */
export type FailureKind =
  | "oom"
  | "no_kernel"
  | "torch_version"
  | "uid"
  | "template"
  | "dataset"
  | "no_samples"
  | "hub"
  | "output_exists"
  | "docker"
  | "killed"
  | "other";

/** Which of a run's files are there to show. */
export interface RunFiles {
  config: boolean;
  trainerLog: boolean;
  results: boolean;
  predictions: boolean;
  log: boolean;
}

/** How a run was started, when the workbench started it or can see its container. */
export interface RunLaunch {
  /** `workbench`: started from the launch form; `agent`: a container the Agent started with the workbench's label. */
  origin: "workbench" | "agent";
  runner: "docker" | "cli" | null;
  gpus: number[];
  queuedAt: string | null;
  startedAt: string | null;
}

/** One row of the task list. */
export interface RunSummary {
  name: string;
  status: RunStatus;
  /** Why: the error line, the exit marker, the results file, or how long it has been quiet. */
  statusDetail: string | null;
  failure: { kind: FailureKind; line: string } | null;
  model: string | null;
  stage: string | null;
  finetuningType: string | null;
  dataset: string | null;
  template: string | null;
  step: number | null;
  totalSteps: number | null;
  percentage: number | null;
  epoch: number | null;
  latestLoss: number | null;
  bestEvalLoss: number | null;
  elapsed: string | null;
  remaining: string | null;
  /** When it started: the launch, else its config's write; ISO 8601. */
  startedAt: string | null;
  /** The newest write among the run's files, ISO 8601. */
  updatedAt: string | null;
  launch: RunLaunch | null;
  /** The workbench can stop it: it is queued or running, and the workbench started it or sees its container. */
  canStop: boolean;
  /** It has ended (done, failed or stopped), so its folder may be deleted. */
  canDelete: boolean;
  files: RunFiles;
}

/** One logged step; a field the step did not log is null. */
export interface CurvePoint {
  step: number;
  epoch: number | null;
  loss: number | null;
  evalLoss: number | null;
  lr: number | null;
  gradNorm: number | null;
}

export interface RunCurves {
  run: string;
  points: CurvePoint[];
  totalSteps: number | null;
  /** Training points were thinned to the cap (every evaluation point is kept). */
  downsampled: boolean;
  /** The trainer log was longer than the handler reads: these are its newest steps. */
  truncated: boolean;
}

export interface RunConfig {
  run: string;
  /** `config.yaml`, or `training_args.yaml` (what LlamaBoard saves) when there is no config.yaml. */
  file: string | null;
  text: string | null;
  truncated: boolean;
}

export type MetricValue = number | string | boolean | null;

export interface MetricsFile {
  file: string;
  values: Record<string, MetricValue>;
}

export interface PredictionRow {
  prompt: string;
  predict: string;
  label: string;
}

export interface RunResults {
  run: string;
  metrics: MetricsFile[];
  predictions: {
    file: string;
    rows: PredictionRow[];
    /** How many rows the file holds, or null when it is too large to count. */
    total: number | null;
  } | null;
}

export interface RunLog {
  run: string;
  file: string | null;
  lines: string[];
  /** The file's size in bytes. */
  size: number;
  /** Only the end of the file is shown. */
  truncated: boolean;
}

/** A config the launch form opens with: a run's own, under a new name (Retrain), or an AI draft. */
export interface LaunchDraft {
  /** The YAML as the form edits it: no output_dir, `<datasets>` / `<builtin>` for dataset_dir. */
  yaml: string;
  name: string;
  gpus: number[];
}

/** Why a config or a launch was refused; the page words it from `code`. */
export type ProblemCode =
  | "syntax"
  | "nested"
  | "duplicate"
  | "anchor"
  | "escape"
  | "multi_doc"
  | "too_large"
  | "missing"
  | "nothing_to_do"
  | "path_value"
  | "model_id"
  | "dataset_dir"
  | "builtin_needs_docker"
  | "unknown_dataset"
  | "bad_run_name"
  | "run_exists"
  | "no_gpu"
  | "unknown_gpu"
  | "not_ready";

export interface Problem {
  code: ProblemCode;
  /** The 1-based line of the YAML it is about. */
  line?: number;
  key?: string;
  value?: string;
}

/** One GPU as the environment check sees it. */
export interface GpuInfo {
  index: number;
  name: string;
  memoryUsedMiB: number;
  memoryTotalMiB: number;
  computeCapability: string | null;
  /** The run of this workbench holding it (running, or queued and first in line). */
  run: string | null;
  /** A process this workbench did not start computes on it. */
  external: boolean;
}

export type EnvMissing = "no_gpu" | "no_runner" | "no_image" | "checking_image";

/** What `GET /env` answers: whether a run can start, and on what. */
export interface EnvReport {
  ready: boolean;
  missing: EnvMissing | null;
  runner: "cli" | "docker" | null;
  cli: boolean;
  docker: boolean;
  /** The Docker image runs use; null for the CLI or when there is none. */
  image: { name: string; torch: string | null; cuda: string | null } | null;
  /** LlamaFactory images Docker has, and whether each runs on these GPUs (null: still checking). */
  images: { name: string; usable: boolean | null }[];
  needsCu128: boolean;
  gpus: GpuInfo[];
  hub: { kind: "huggingface" | "mirror" | "modelscope"; reachable: boolean | null };
  /** Where models are cached: the server's HF_HOME, or a cache every PenguinHarness on this computer shares. */
  cache: "hf_home" | "shared";
  /** LlamaFactory's demo datasets come with the Docker image. */
  builtinDatasets: boolean;
}

export type DatasetFormat = "alpaca" | "sharegpt" | "openai" | "preference" | "text";

export interface DatasetInfo {
  name: string;
  source: "builtin" | "user";
  format: DatasetFormat | null;
  /** Rows, when known. */
  rows: number | null;
  /** Stages the data suits. */
  stages: string[];
  /** A file in the datasets folder without an entry in its dataset_info.json yet. */
  unregistered?: boolean;
}

export interface DatasetPreview {
  name: string;
  format: DatasetFormat;
  rows: number;
  /** Up to three rows, each a short `[input, output]` pair. */
  samples: [string, string][];
}

export type AssistKind = "configure" | "diagnose" | "prepare";

/** An AI assist: a Session the workbench started for judgement, never to train. */
export interface AssistView {
  id: string;
  kind: AssistKind;
  sessionId: string;
  run: string | null;
  status: "running" | "completed" | "failed";
  createdAt: string;
  answer: string | null;
  error: string | null;
}

export interface ApiErrorBody {
  code: string;
  message: string;
}
