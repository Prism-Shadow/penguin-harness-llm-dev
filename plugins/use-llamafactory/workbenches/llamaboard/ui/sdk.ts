/**
 * The page SDK the server serves beside the workbench (`../sdk/workbench.js`): following an AI
 * assist's Session live, stopping it, and the app's own model picker. It is imported through a
 * variable, which the page check leaves alone, and typed here for what this page calls. Null: a
 * server without the page SDK — the page then only polls.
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

export interface PageSdk {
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
