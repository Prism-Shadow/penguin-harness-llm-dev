/**
 * What the handler answers. The pages keep their own copy (ui/types.ts): a page may not import
 * a file outside ui/, so a change here is made there too.
 */

/**
 * A run's state, read from its files:
 * - `running`: no results yet, and LlamaFactory wrote to the run recently;
 * - `done`: a results file, newer than the trainer log, or an exit marker of status 0;
 * - `failed`: the log ends in an error, or an exit marker of another status;
 * - `stopped`: no results, no error, and nothing written for a while (the process went away).
 */
export type RunStatus = "running" | "done" | "failed" | "stopped";

/** Which of a run's files are there to show. */
export interface RunFiles {
  config: boolean;
  trainerLog: boolean;
  results: boolean;
  predictions: boolean;
  log: boolean;
}

/** One row of the Runs table. */
export interface RunSummary {
  name: string;
  status: RunStatus;
  /** Why: the error line, the exit marker, the results file, or how long it has been quiet. */
  statusDetail: string | null;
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
  /** The newest write among the run's files, ISO 8601. */
  updatedAt: string | null;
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

export interface ApiErrorBody {
  code: string;
  message: string;
}
