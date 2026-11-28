/**
 * Deploy & Test: the router model served by LlamaFactory (`llamafactory-cli api`, a container on
 * the serve GPU) behind the pipeline's gateway (`router-lab serve`, a detached process), the
 * gateway's health and cumulative stats, and the playground's live questions. Every live call
 * counts against the live-test budget; the handler talks to both servers on 127.0.0.1 and the
 * page only ever talks to the handler.
 */
import { conflict } from "./errors.js";
import type { JobRunner, JobView } from "./jobs.js";
import { jobView } from "./jobs.js";
import type { Store } from "./state.js";
import type { TierName, Tiers } from "./tiers.js";
import { tierSpec } from "./tiers.js";
import type { Deployment, Job, LiveSpend, Settings } from "./types.js";

export type Fetch = (url: string, init?: { method?: string; headers?: Record<string, string>; body?: string; signal?: AbortSignal }) => Promise<{
  ok: boolean;
  status: number;
  headers: { get(name: string): string | null };
  text(): Promise<string>;
}>;

export const gatewayUrl = (port: number) => `http://127.0.0.1:${port}`;
export const routerUrl = (port: number) => `http://127.0.0.1:${port}/v1`;

async function getJson(fetcher: Fetch, url: string, timeoutMs: number): Promise<unknown | null> {
  try {
    const res = await fetcher(url, { signal: AbortSignal.timeout(timeoutMs) });
    if (!res.ok) return null;
    const text = await res.text();
    try {
      return JSON.parse(text) as unknown;
    } catch {
      return text;
    }
  } catch {
    return null;
  }
}

/**
 * The router model's first answer takes many seconds (kernel warm-up), later ones milliseconds:
 * one request in the router's own prompt shape before the deployment counts as ready. One
 * warm-up at a time per API job; a second caller waits for the first.
 */
const warming = new Map<string, Promise<boolean>>();
const WARM_UP_PROMPT =
  "Rate how likely a small fast model is to answer this question wrong. Reply with one number between 0 and 1.\nWhat is 1 + 1?";

function warmUp(fetcher: Fetch, deploy: Deployment): Promise<boolean> {
  const running = warming.get(deploy.apiJob);
  if (running) return running;
  const attempt = (async () => {
    try {
      const res = await fetcher(`${routerUrl(deploy.apiPort)}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "router", messages: [{ role: "user", content: WARM_UP_PROMPT }], temperature: 0, max_tokens: 8 }),
        signal: AbortSignal.timeout(180_000),
      });
      await res.text();
      return res.ok;
    } catch {
      return false;
    }
  })();
  warming.set(deploy.apiJob, attempt);
  void attempt.finally(() => warming.delete(deploy.apiJob));
  return attempt;
}

export interface DeployStatus {
  deploy: Deployment | null;
  api: JobView | null;
  gateway: JobView | null;
  /** Both jobs running and both servers answering. */
  ready: boolean;
  health: { api: boolean; gateway: boolean };
  stats: Record<string, unknown> | null;
  /** The gateway's base URL on the server's machine. */
  url: string | null;
  live: LiveSpend & { budgetCny: number };
}

export async function deployStatus(
  runner: JobRunner,
  store: Store,
  settings: Settings,
  fetcher: Fetch,
): Promise<DeployStatus> {
  const state = store.read();
  const live = { ...state.live, budgetCny: settings.liveBudgetCny };
  const deploy = state.deploy;
  if (!deploy) return { deploy: null, api: null, gateway: null, ready: false, health: { api: false, gateway: false }, stats: null, url: null, live };
  const find = (id: string): Job | undefined => state.jobs.find((job) => job.id === id);
  const apiJob = find(deploy.apiJob);
  const gwJob = find(deploy.gatewayJob);
  const api = apiJob ? jobView(runner, apiJob) : null;
  const gateway = gwJob ? jobView(runner, gwJob) : null;
  const apiUp = api?.status === "running" && (await getJson(fetcher, `${routerUrl(deploy.apiPort)}/models`, 2000)) !== null;
  const gwUp = gateway?.status === "running" && (await getJson(fetcher, `${gatewayUrl(deploy.gatewayPort)}/healthz`, 2000)) !== null;
  let warmedAt = deploy.warmedAt;
  if (apiUp && warmedAt === undefined && (await warmUp(fetcher, deploy))) {
    warmedAt = new Date().toISOString();
    await store.update((s) => {
      if (s.deploy && s.deploy.apiJob === deploy.apiJob) s.deploy.warmedAt = warmedAt;
    });
  }
  const stats = gwUp ? ((await getJson(fetcher, `${gatewayUrl(deploy.gatewayPort)}/v1/router/stats`, 3000)) as Record<string, unknown> | null) : null;
  return {
    deploy: { ...deploy, ...(warmedAt !== undefined ? { warmedAt } : {}) },
    api,
    gateway,
    ready: apiUp && gwUp && warmedAt !== undefined,
    health: { api: apiUp, gateway: gwUp },
    stats: stats && typeof stats === "object" ? stats : null,
    url: gatewayUrl(deploy.gatewayPort),
    live,
  };
}

/** A deployment whose two jobs both ended is no deployment. */
export function deploymentActive(state: { deploy: Deployment | null; jobs: Job[] }): boolean {
  const d = state.deploy;
  if (!d) return false;
  return state.jobs.some((job) => (job.id === d.apiJob || job.id === d.gatewayJob) && job.status === "running");
}

export interface AskResult {
  answer: string;
  score: number | null;
  /** Which tier answered. */
  tier: TierName | null;
  /** The model as the gateway named it. */
  model: string | null;
  threshold: number | null;
  latencyMs: number;
  costCny: number | null;
  /** What the same question would have cost on the strong tier. */
  costIfStrongCny: number | null;
  /** The answer's tokens; the reasoning tokens are where the cheap tier saves. */
  promptTokens: number | null;
  completionTokens: number | null;
  reasoningTokens: number | null;
  live: LiveSpend & { budgetCny: number };
}

interface GatewayBody {
  choices?: { message?: { content?: unknown } }[];
  usage?: { prompt_tokens?: unknown; completion_tokens?: unknown; completion_tokens_details?: { reasoning_tokens?: unknown } };
  router?: {
    score?: unknown;
    model?: unknown;
    tier?: unknown;
    spec?: unknown;
    reasoning_effort?: unknown;
    threshold?: unknown;
    cost_cny?: unknown;
    cost_if_hy4_cny?: unknown;
    cost_if_strong_cny?: unknown;
  };
  error?: unknown;
}

/**
 * The tier that answered, from what the gateway says: its tier, its `model@effort` spec, its
 * effort, and failing those its own rule (above the threshold is the strong tier).
 */
export function answeringTier(router: NonNullable<GatewayBody["router"]>, tiers: Tiers): TierName | null {
  if (router.tier === "strong" || router.tier === "cheap") return router.tier;
  if (router.tier === "flash") return "cheap";
  for (const value of [router.spec, router.model]) {
    if (typeof value !== "string") continue;
    if (value === tierSpec(tiers.strong) && value !== tierSpec(tiers.cheap)) return "strong";
    if (value === tierSpec(tiers.cheap) && value !== tierSpec(tiers.strong)) return "cheap";
  }
  if (typeof router.reasoning_effort === "string" && tiers.cheap.reasoning_effort !== tiers.strong.reasoning_effort) {
    if (router.reasoning_effort === tiers.strong.reasoning_effort) return "strong";
    if (router.reasoning_effort === tiers.cheap.reasoning_effort) return "cheap";
  }
  const score = num(router.score);
  const threshold = num(router.threshold);
  // No score means the router failed, and the gateway then sends the question to the strong tier.
  if (score === null) return threshold === null ? null : "strong";
  return threshold === null ? null : score > threshold ? "strong" : "cheap";
}

const num = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : null);

/**
 * Live questions in flight from this workbench. TokenDance allows 10 concurrent requests per key,
 * shared with whatever else uses it (labeling runs on the same key), so the playground keeps to 2.
 */
let inFlight = 0;
export const MAX_LIVE_IN_FLIGHT = 2;

/** One live question through the gateway, refused once the live-test budget is spent. */
export async function ask(store: Store, settings: Settings, fetcher: Fetch, question: string): Promise<AskResult> {
  if (inFlight >= MAX_LIVE_IN_FLIGHT)
    throw conflict("busy", `${MAX_LIVE_IN_FLIGHT} live questions are already waiting for their answers`, "Wait for one of them to answer, then ask again.");
  inFlight++;
  try {
    return await askOnce(store, settings, fetcher, question);
  } finally {
    inFlight--;
  }
}

async function askOnce(store: Store, settings: Settings, fetcher: Fetch, question: string): Promise<AskResult> {
  const state = store.read();
  if (!state.deploy || !deploymentActive(state))
    throw conflict("not_deployed", "The router is not deployed", 'Deploy a checkpoint first: POST /deploy {"run","checkpoint"}.');
  if (state.live.spentCny >= settings.liveBudgetCny)
    throw conflict(
      "live_budget",
      `The live-test budget (CNY ${settings.liveBudgetCny}) is spent: CNY ${state.live.spentCny.toFixed(4)}`,
      "Raise liveBudgetCny in the settings to ask more.",
    );
  const started = Date.now();
  let res: Awaited<ReturnType<Fetch>>;
  try {
    res = await fetcher(`${gatewayUrl(state.deploy.gatewayPort)}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "router-lab", messages: [{ role: "user", content: question }] }),
      signal: AbortSignal.timeout(300_000),
    });
  } catch (error) {
    throw conflict(
      "gateway_unreachable",
      `The gateway did not answer: ${error instanceof Error ? error.message : String(error)}`,
      "GET /deploy shows whether it runs; its log is GET /jobs/<gateway job>/logs.",
    );
  }
  const latencyMs = Date.now() - started;
  const text = await res.text();
  let body: GatewayBody = {};
  try {
    body = JSON.parse(text) as GatewayBody;
  } catch {
    // not JSON: reported below
  }
  if (!res.ok)
    throw conflict(
      "gateway_error",
      `The gateway answered ${res.status}: ${text.slice(0, 300)}`,
      "Read the gateway's log (GET /jobs/<gateway job>/logs).",
    );
  const router = body.router ?? {};
  const costCny = num(router.cost_cny) ?? num(res.headers.get("x-router-cost-cny") === null ? undefined : Number(res.headers.get("x-router-cost-cny")));
  const costIfStrongCny = num(router.cost_if_strong_cny) ?? num(router.cost_if_hy4_cny);
  const live = await store.update((s) => {
    s.live.spentCny += costCny ?? 0;
    s.live.ifStrongCny += costIfStrongCny ?? 0;
    s.live.requests += 1;
    return s.live;
  });
  const content = body.choices?.[0]?.message?.content;
  return {
    answer: typeof content === "string" ? content : "",
    score: num(router.score),
    tier: answeringTier(router, settings.tiers),
    model: typeof router.model === "string" ? router.model : res.headers.get("x-router-model"),
    threshold: num(router.threshold),
    latencyMs,
    costCny,
    costIfStrongCny,
    promptTokens: num(body.usage?.prompt_tokens),
    completionTokens: num(body.usage?.completion_tokens),
    reasoningTokens: num(body.usage?.completion_tokens_details?.reasoning_tokens),
    live: { ...live, budgetCny: settings.liveBudgetCny },
  };
}
