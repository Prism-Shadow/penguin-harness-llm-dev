import type { Tiers } from "./tiers.js";

/**
 * The shapes the handler keeps in host state (`state.json`) and answers over its API. The page
 * keeps its own copy of the answered shapes in `ui/types.ts`: a page cannot import a file
 * outside `ui/`.
 */

/**
 * What a job does. `api` is the router model's LlamaFactory server, `serve` the gateway, `image`
 * the build of the LlamaFactory image (its run is `image`).
 */
export type JobKind =
  | "collect"
  | "answer"
  | "label"
  | "train"
  | "predict"
  | "evaluate"
  | "api"
  | "serve"
  | "replay"
  | "image";

/**
 * `running` until the container or process is gone. A job that ended on its own is
 * `succeeded` (exit 0) or `failed`; one stopped through abort is `aborted`; one whose container
 * or process vanished without leaving an exit code is `lost`.
 */
export type JobStatus = "running" | "succeeded" | "failed" | "aborted" | "lost";

export const TERMINAL: readonly JobStatus[] = ["succeeded", "failed", "aborted", "lost"];

/** How a job runs: a named Docker container, or a detached process with an exit file. */
export type JobRuntime = "docker" | "process";

export interface Job {
  id: string;
  kind: JobKind;
  run: string;
  runtime: JobRuntime;
  /** The container's name (`router-lab-<kind>-<run>-<job>`) for a Docker job. */
  container?: string;
  /** The detached process group's leader for a process job. */
  pid?: number;
  /** The GPU a Docker job holds while it runs. */
  gpu?: number;
  status: JobStatus;
  startedAt: string;
  endedAt?: string;
  exitCode?: number | null;
  /** The validated input the job was started with. */
  args: Record<string, unknown>;
  /** Why it failed, in the API's error shape. */
  error?: ApiErrorBody;
}

export interface ApiErrorBody {
  code: string;
  message: string;
  /** What to do about it, in one sentence. */
  next: string;
}

export interface Settings {
  /** Where run directories live. */
  runRoot: string;
  /** The LlamaFactory image every Docker job runs. */
  image: string;
  /** The image's digest as the recipes recorded it; shown, and checked against the local image. */
  imageDigest: string;
  trainGpu: number;
  serveGpu: number;
  /** The base model on disk; `baseModelId` is pulled from the Hub when the path is missing. */
  baseModelPath: string;
  baseModelId: string;
  /** The Hugging Face endpoint for downloads (a mirror), or empty for the default. */
  hfEndpoint: string;
  /** The Hugging Face cache (`HF_HOME`), or empty for the workbench's own cache folder. */
  hfHome: string;
  /** A proxy for downloads, passed to the one command that downloads; empty for none. */
  downloadProxy: string;
  /** The labeling budget in CNY. */
  labelBudgetCny: number;
  /** The budget for live gateway calls from the playground and the replay, in CNY. */
  liveBudgetCny: number;
  /** The `uv` executable; empty finds it on PATH or in ~/.local/bin. */
  uvPath: string;
  /** The plugin package (holding `pipeline/` and `data/`); empty finds it through the plugin prefix. */
  packageDir: string;
  /** The router model's API port (LlamaFactory `api`) and the gateway's port, on 127.0.0.1. */
  apiPort: number;
  gatewayPort: number;
  /** The two tiers the router chooses between (./tiers.ts): the cheap one and the strong one. */
  tiers: Tiers;
}

export type Reasoning = "default" | "none" | "minimal" | "low" | "medium" | "high";
export const REASONING: readonly Reasoning[] = ["default", "none", "minimal", "low", "medium", "high"];

/** A run directory's record in state; its files are the truth for everything else. */
export interface RunMeta {
  id: string;
  title: string;
  /** `bundled`: copied from the package's dataset snapshot; `new`: built here. */
  source: "bundled" | "new";
  createdAt: string;
  /** For a new run: what collect is asked for. */
  size?: number;
  seed?: number;
  mix?: Record<string, number>;
}

export interface Deployment {
  run: string;
  checkpoint: string;
  threshold: number;
  apiJob: string;
  gatewayJob: string;
  apiPort: number;
  gatewayPort: number;
  startedAt: string;
  /** When the router model answered its warm-up request; the deployment is ready only after it. */
  warmedAt?: string;
}

export interface LiveSpend {
  /** What the playground and replays spent through the gateway, in CNY. */
  spentCny: number;
  /** What the same requests would have cost on the strong tier. */
  ifStrongCny: number;
  requests: number;
}

export interface State {
  v: 1;
  settings: Partial<Settings>;
  runs: RunMeta[];
  jobs: Job[];
  deploy: Deployment | null;
  live: LiveSpend;
}
