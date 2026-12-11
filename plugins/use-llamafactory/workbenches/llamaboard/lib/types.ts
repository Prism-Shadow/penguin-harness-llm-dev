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

/** A config a checklist opens with: an AI draft, or a run's own under a new name (Retrain). */
export interface LaunchDraft {
  /** The YAML as the checklist edits it: no output_dir, `<datasets>` / `<builtin>` for dataset_dir. */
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
  backend?: "npu";
  physicalIndex?: number;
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
  /** The file in the datasets folder (a user dataset), or null: a built-in, or a Hugging Face dataset. */
  file: string | null;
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

export type AssistKind = "configure" | "diagnose" | "prepare" | "rsi";

/**
 * An AI assist: a Session the workbench started for judgement. Only an RSI trains, and only
 * through the handler's own round route, after the user pressed its button.
 */
export interface AssistView {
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
  /** configure: the conversation it belongs to — the id of its first assist (its own id for the first). */
  thread: string | null;
  /** The run the user started by confirming this assist's checklist; one confirm, one run. */
  started: AssistStarted | null;
  /** rsi: its baseline, its rounds and how it ended. */
  rsi: RsiRecord | null;
  /** The work folder it began in; null for one saved before assists recorded it. */
  root: string | null;
  /** diagnose, rsi: when its run was made (its config's write time), so a run made again under the name is not this one's. */
  runCreatedAt: string | null;
}

/** One round of an RSI: the run the handler started for it, its learning rate, and why the Agent chose that. */
export interface RsiRound {
  round: number;
  run: string;
  lr: number;
  /** The Agent's hypothesis (round 1) or its decision from the round before (round 2), in the user's language. */
  why: string;
  at: string;
}

/** What an RSI assist keeps: the finished run it starts from, the rounds it ran, and how it ended. */
export interface RsiRecord {
  baseline: string;
  /** The baseline's learning rate as its config set it; null when it set none. */
  baseLr: number | null;
  rounds: RsiRound[];
  /** The user stopped it: no round may start any more. */
  stopped: boolean;
  /** What the Agent concluded: the best run, and a few sentences for the user. */
  conclusion: { best: string; summary: string } | null;
}

/** One run of an RSI, the baseline (round 0) or a round, with its results as the run's own files say. */
export interface RsiEntry {
  round: number;
  run: string;
  lr: number | null;
  why: string | null;
  /** `missing`: the run's folder is gone. */
  status: RunStatus | "missing";
  step: number | null;
  totalSteps: number | null;
  latestLoss: number | null;
  bestEvalLoss: number | null;
  /** The step of the best eval loss. */
  bestEvalStep: number | null;
  /** The eval loss curve as `[step, loss]` pairs, at most RSI_CURVE_POINTS of them. */
  evalLoss: [number, number][];
  link: string | null;
}

/** An RSI as `GET /assists/<id>/rsi` (and `rsi` of `GET /assists/<id>`) answers it. */
export interface RsiView {
  id: string;
  status: "running" | "completed" | "failed";
  stopped: boolean;
  maxRounds: number;
  /** The baseline first, then each round. */
  entries: RsiEntry[];
  /** The finished entry with the lowest best eval loss, read from the runs; null before one has any. */
  best: string | null;
  conclusion: { best: string; summary: string } | null;
}

/** An assist that is working now, as the work folder settings name it. */
export interface WorkingAssist {
  id: string;
  kind: AssistKind;
  run: string | null;
  sessionId: string;
  createdAt: string;
}

/** The run a confirmed checklist started, and when. */
export interface AssistStarted {
  run: string;
  at: string;
}

/** A started run as the page shows it: with the Web App address of its task page, when there is one. */
export interface StartedRun extends AssistStarted {
  link: string | null;
}

/** The checklist rows an assist explains, each with one plain line of why. */
export type WhyKey = "model" | "dataset" | "method" | "learning_rate" | "length" | "lora_rank" | "batch" | "gpu" | "name";
export type DraftWhy = Partial<Record<WhyKey, string>>;

/** What an assist drafted, as its checklist shows it. */
export interface DraftCard {
  /** The config, run name and GPUs; null when the turn wrote none (a question, a failure, still running). */
  draft: LaunchDraft | null;
  /** What the Agent wrote for the user once the turn ended: plain words, no paths. */
  summary: string | null;
  why: DraftWhy;
  /** How long the run should take, in the Agent's words: 「约 3 分钟」, "about 3 min". */
  estimate: string | null;
  /**
   * The config keys the user's request set in so many words (`learning_rate`, `lora_alpha`, …), as
   * the Agent says: the checklist keeps them when another row changes.
   */
  asked: string[];
  /**
   * Whether the draft's model is already in the model cache its run would read: false means the
   * run first downloads it, which the estimate leaves out; null when that cannot be told.
   */
  modelCached: boolean | null;
  /** What the handler finds wrong with the draft now. */
  problems: Problem[];
  /**
   * The checklist as the Agent wrote it, so a row the user changed says so instead of keeping a
   * reason given for another value; null when the turn wrote none. Equal to `draft` until a run
   * started from an edited checklist.
   */
  suggested: LaunchDraft | null;
  /** The run its checklist started; its card is then read-only and shows what started. */
  started: StartedRun | null;
}

/** What `GET /assists/<id>` answers. */
export interface AssistDetail extends DraftCard {
  assist: AssistView;
  /** rsi: the baseline and its rounds with their results; null for the other kinds. */
  rsi: RsiView | null;
}

/** One turn of a launch-page conversation, as the page shows it, with its checklist. */
export interface ThreadTurn extends DraftCard {
  id: string;
  status: "running" | "completed" | "failed";
  request: string | null;
  error: string | null;
  createdAt: string;
}

/** What starting a run answers (`POST /runs`, `POST /assists/<id>/confirm`). */
export interface RunStarted {
  run: RunSummary;
  /** The Web App address of the run's task page; null when the workbench cannot tell it. */
  link: string | null;
}

/** Why a work folder was refused; the page words it from `code`. */
export type WorkFolderProblemCode =
  | "not_absolute"
  | "dot_segments"
  | "link"
  | "not_dir"
  | "system"
  | "nested"
  | "unwritable"
  | "confirm_needed"
  | "busy";

export interface WorkFolderProblem {
  code: WorkFolderProblemCode;
  /** The path it is about: the link, the file in the way, the real path to use instead. */
  value?: string;
}

/** One folder the workbench used, with how many runs it holds. */
export interface WorkFolderEntry {
  path: string;
  isDefault: boolean;
  /** Runs under its runs/ folder; null when it is no longer there. */
  runs: number | null;
}

/** What `GET /settings` answers about the work folder. */
export interface WorkFolderView {
  /** The folder in effect: its runs/, datasets/ and drafts/ hold everything the workbench keeps. */
  path: string;
  isDefault: boolean;
  defaultPath: string;
  /** The home folder of this computer's user, so the page can write a path under it as ~/…. */
  home: string;
  runs: number;
  /** Folders used before (the default among them when it is not in effect), newest first. */
  recent: WorkFolderEntry[];
  /** It cannot change now: a run is queued or running, or an AI assist is working. */
  locked: boolean;
  /** The AI assists working now, so the page can say which and offer to stop them. */
  working: WorkingAssist[];
  /** The chosen folder no longer holds up (removed, or a link now): the default is in effect. */
  fellBack: string | null;
}

/** What checking a folder before using it answers. */
export interface WorkFolderCheck {
  /** The folder as it would be saved (a leading ~ expanded, a trailing slash dropped). */
  path: string;
  problems: WorkFolderProblem[];
  /** It lies outside the home folder and the default folder: the user must confirm it. */
  needsConfirm: boolean;
  exists: boolean;
  /** Runs already under its runs/ folder. */
  runs: number;
}

export interface ApiErrorBody {
  code: string;
  message: string;
}
