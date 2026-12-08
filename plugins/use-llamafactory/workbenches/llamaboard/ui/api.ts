/** The page's calls to its handler, relative to the page; a refusal throws ApiFailure with its problems. */
import type { ApiErrorBody, Problem } from "./types.js";

export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly problems: Problem[] = [],
  ) {
    super(message);
  }
}

async function call<T>(method: string, route: string, init: { json?: unknown; bytes?: ArrayBuffer } = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`../api${route}`, {
      method,
      cache: "no-store",
      headers: init.json !== undefined ? { "content-type": "application/json" } : init.bytes !== undefined ? { "content-type": "application/octet-stream" } : undefined,
      body: init.json !== undefined ? JSON.stringify(init.json) : init.bytes,
    });
  } catch (error) {
    throw new ApiFailure(0, "network", error instanceof Error ? error.message : String(error));
  }
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text === "" ? null : JSON.parse(text);
  } catch {
    parsed = null;
  }
  if (!res.ok) {
    const body = parsed as { error?: ApiErrorBody; problems?: Problem[] } | null;
    throw new ApiFailure(res.status, body?.error?.code ?? "http_error", body?.error?.message ?? `HTTP ${res.status}`, body?.problems ?? []);
  }
  return parsed as T;
}

export const get = <T>(route: string) => call<T>("GET", route);
export const post = <T>(route: string, json: unknown = {}) => call<T>("POST", route, { json });
export const put = <T>(route: string, json: unknown = {}) => call<T>("PUT", route, { json });
export const del = <T>(route: string) => call<T>("DELETE", route);
export const upload = <T>(route: string, bytes: ArrayBuffer) => call<T>("POST", route, { bytes });

export const runPath = (run: string, rest = "") => `/runs/${encodeURIComponent(run)}${rest}`;
