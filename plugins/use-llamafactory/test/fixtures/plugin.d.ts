type Opaque<Name extends string> = { readonly __opaque: Name };
export type Array_agentId_string = Array<{ agentId: (string) }>;
export type WorkbenchApprovalMode = ('allow-all'|'deny-all');
export type Array_WorkbenchInput = Array<WorkbenchInput>;
export type WorkbenchInput = { text: (string) };
export type WorkbenchResult = { status: ('running'|'completed'|'failed'); text: (string); error: (null|string) };
export type WorkbenchRecord = { timestamp: (string); type: (string); payload: { [key: string]: (unknown); type?: (string) }; origin?: Array_string };
export type Array_string = (string[]);
export type WorkbenchDataLevel = ('server'|'agent'|'machine');
export type WorkbenchDataPaths = { dataDir: (string); cacheDir: (string); stateDir: (string) };
export interface WorkbenchHost {
  listAgents: () => Array_agentId_string;
  createSession: (a0?: ({ agentId?: (string); model?: { provider: (string); modelId: (string) }; approvalMode?: WorkbenchApprovalMode } | (undefined))) => Promise<{ sessionId: (string) }>;
  run: (a0: (string), a1: Array_WorkbenchInput) => Promise<{ sessionId: (string); queued: (boolean) }>;
  sessionStatus: (a0: (string)) => (string);
  sessionTitle: (a0: (string)) => (null|string);
  sessionResult: (a0: (string)) => Promise<WorkbenchResult>;
  subscribe: (a0: (string), a1: ((a0: WorkbenchRecord) => void)) => (() => void);
  dataPaths: (a0?: (WorkbenchDataLevel | (undefined))) => WorkbenchDataPaths;
  socketPath: (a0: (string), a1?: (WorkbenchDataLevel | (undefined))) => (string);
  getState: () => (unknown);
  setState: (a0: (unknown)) => Promise<void>;
  log: (a0: (string)) => void;
  pageId: (string);
}
export type Record_string_string = { [key: string]: (string) };
export interface WorkbenchMain {
  handle: (a0: { method: (string); path: (string); query: Record_string_string; headers: Record_string_string; body: (unknown); bytes?: Uint8Array }) => Promise<{ status?: (number); headers?: Record_string_string; body?: (unknown); bytes?: Uint8Array; stream?: AsyncIterable<((string) | Uint8Array)> }>;
}

export type WorkbenchRequest = Parameters<WorkbenchMain["handle"]>[0];
export type WorkbenchResponse = Awaited<ReturnType<WorkbenchMain["handle"]>>;
export interface WorkbenchModuleCtx<Use> {
  use: Use;
  /** This workbench's page id (`page-YYYY-MM-DD-HH-mm-ss-<8 hex>`), which its Sessions record as their `source`. */
  readonly pageId: string;
  /** Runs when the tree is disposed (a reload, a removal, the platform going away). */
  effect(dispose: () => void): void;
}
export interface WorkbenchRootModule {
  create(ctx: WorkbenchModuleCtx<{ host: WorkbenchHost }>): {
    api: { main: WorkbenchMain } & Record<string, unknown>;
  };
}
/** Any other module of the package: what it uses is whatever its own manifest requires. */
export interface WorkbenchModule {
  create(ctx: WorkbenchModuleCtx<Record<string, unknown>>): { api?: Record<string, unknown> };
}
/** The default export of index.ts: `export default { … } satisfies WorkbenchPackage`. */
export interface WorkbenchPackage {
  modules: { Workbench: WorkbenchRootModule; [name: string]: WorkbenchRootModule | WorkbenchModule };
}
