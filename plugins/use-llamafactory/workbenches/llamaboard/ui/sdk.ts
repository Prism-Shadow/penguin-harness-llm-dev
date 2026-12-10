/**
 * The page SDK the server serves beside the workbench (`../sdk/workbench.js`): following an AI
 * assist's Session live, stopping it, answering the approvals it waits on, and the app's own
 * model picker. It is imported through a variable, which the page check leaves alone, and typed
 * here for what this page calls. Null: a server without the page SDK — the page then only polls.
 */

export interface ChatModel {
  provider: string;
  modelId: string;
  label: string;
}

export interface SessionRecord {
  payload: { type?: string; text?: unknown; name?: unknown; [key: string]: unknown };
  origin?: unknown;
}

export interface SessionReader {
  on(event: "event", listener: (event: { record: SessionRecord }) => void): void;
  on(event: "reset", listener: () => void): void;
  close(): void;
}

/** The signed-in reader's door of the server this page came from (`/api`, or a machine's). */
export interface Transport {
  get<T>(path: string, opts?: { signal?: AbortSignal }): Promise<{ status: number; body: T | null }>;
  post<T>(path: string, body?: unknown, opts?: { signal?: AbortSignal }): Promise<{ status: number; body: T | null }>;
}

export interface PageSdk {
  /** Absent from a server that predates it: the page then cannot answer approvals. */
  transport?: Transport;
  followSession(sessionId: string, options?: { tailLimit?: number }): SessionReader;
  abortSession(sessionId: string): Promise<boolean>;
  chooseChatModel(current?: { provider: string; modelId: string } | null): Promise<ChatModel | null>;
  getChatModel(current?: { provider: string; modelId: string } | null): Promise<ChatModel | null>;
}

const SDK_URL: string = "../sdk/workbench.js";
let loading: Promise<PageSdk | null> | null = null;

export function loadSdk(): Promise<PageSdk | null> {
  loading ??= import(SDK_URL).then(
    (m) => m as PageSdk,
    () => null,
  );
  return loading;
}
