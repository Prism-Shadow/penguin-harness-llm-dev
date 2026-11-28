/**
 * The handler's answers as the page reads them: a copy of the shapes in ../lib/types.ts and
 * the route modules, since a page cannot import a file outside ui/.
 */
export type JobKind = "collect" | "answer" | "label" | "train" | "predict" | "evaluate" | "api" | "serve" | "replay" | "image";
export type JobStatus = "running" | "succeeded" | "failed" | "aborted" | "lost";

export interface ApiErrorBody {
  code: string;
  message: string;
  next: string;
}

export interface Job {
  id: string;
  kind: JobKind;
  run: string;
  runtime: "docker" | "process";
  container?: string;
  gpu?: number;
  status: JobStatus;
  startedAt: string;
  endedAt?: string;
  exitCode?: number | null;
  args: Record<string, unknown>;
  error?: ApiErrorBody;
  terminal: boolean;
  progress: Record<string, unknown> | null;
  result: Record<string, unknown> | null;
  spentCny: number | null;
  logTail: string[];
  train?: TrainProgress;
}

export interface LossPoint {
  step: number;
  loss: number | null;
  evalLoss: number | null;
  lr: number | null;
  epoch: number | null;
}

export interface TrainProgress {
  points: LossPoint[];
  totalSteps: number | null;
  percentage: number | null;
  elapsed: string | null;
  remaining: string | null;
}

export interface Settings {
  runRoot: string;
  image: string;
  imageDigest: string;
  trainGpu: number;
  serveGpu: number;
  baseModelPath: string;
  baseModelId: string;
  hfEndpoint: string;
  hfHome: string;
  downloadProxy: string;
  labelBudgetCny: number;
  liveBudgetCny: number;
  uvPath: string;
  packageDir: string;
  apiPort: number;
  gatewayPort: number;
  tiers: Tiers;
}

export interface TierPrices {
  inputMiss: number;
  inputHit: number;
  output: number;
  offPeak?: { inputMiss: number; inputHit: number; output: number };
}

export interface Tier {
  name: string;
  provider: string;
  baseUrl: string;
  model: string;
  reasoning_effort: string;
  keyFile: string;
  prices: TierPrices;
}

export interface Tiers {
  cheap: Tier;
  strong: Tier;
}

export interface Run {
  id: string;
  title: string;
  source: "bundled" | "new";
  createdAt: string;
  size?: number;
  seed?: number;
  mix?: Record<string, number>;
  dir: string;
  counts: { candidates: number; answers: number; labeled: number };
  ready: { candidates: boolean; answers: boolean; labeled: boolean; dataset: boolean; outcomes: boolean };
  checkpoints: number;
}

export interface LiveSpend {
  spentCny: number;
  ifStrongCny: number;
  requests: number;
  budgetCny: number;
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
}

export interface Overview {
  settings: Settings;
  runs: Run[];
  jobs: Job[];
  deploy: Deployment | null;
  live: LiveSpend;
  gpus: { train: string | null; serve: string | null };
}

export interface SourceRow {
  source: string;
  n: number;
  cheapFirst: number | null;
  cheapMean: number | null;
  strong: number | null;
  cheap3of3: number | null;
  cheap0of3: number | null;
  cheapMixed: number | null;
  labels: [number, number, number, number];
  spendCny: number | null;
}

export interface DatasetStats {
  total: number;
  splits: { train: number; val: number; test: number; excluded: number; unanswered: number };
  histogram: { trainVal: [number, number, number, number]; test: [number, number, number, number] };
  sources: SourceRow[];
  gates: { cheapMissStrongHit: number | null; cheapAlwaysRight: number | null; ok: boolean };
  spentCny: number | null;
  stats: Record<string, unknown> | null;
}

export interface Checkpoint {
  name: string;
  method: "full" | "lora" | null;
  status: JobStatus | "unknown";
  jobId: string | null;
  startedAt: string | null;
  args: Record<string, unknown>;
  finalLoss: number | null;
  steps: number | null;
  complete: boolean;
  predictions: boolean;
  metrics: string[];
}

export interface DeployStatus {
  deploy: Deployment | null;
  api: Job | null;
  gateway: Job | null;
  ready: boolean;
  health: { api: boolean; gateway: boolean };
  stats: Record<string, unknown> | null;
  url: string | null;
  live: LiveSpend;
}

export interface AskResult {
  answer: string;
  score: number | null;
  tier: "cheap" | "strong" | null;
  model: string | null;
  threshold: number | null;
  latencyMs: number;
  costCny: number | null;
  costIfStrongCny: number | null;
  promptTokens: number | null;
  completionTokens: number | null;
  reasoningTokens: number | null;
  live: LiveSpend;
}

export interface Doctor {
  ok: boolean;
  checks: Record<string, { ok: boolean; fix?: string; blackwell?: boolean; [key: string]: unknown }>;
}
