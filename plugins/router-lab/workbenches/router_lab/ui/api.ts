/** The page's calls to its handler: relative to the page, JSON both ways, refusals as ApiFailure. */
import type { ApiErrorBody } from "./types.js";

export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly next: string,
  ) {
    super(message);
  }
}

export async function api<T>(method: "GET" | "POST" | "PUT", route: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`../api${route}`, {
      method,
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    throw new ApiFailure(0, "network", error instanceof Error ? error.message : String(error), "");
  }
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text === "" ? null : JSON.parse(text);
  } catch {
    parsed = null;
  }
  if (!res.ok) {
    const err = (parsed as { error?: ApiErrorBody } | null)?.error;
    throw new ApiFailure(res.status, err?.code ?? "http_error", err?.message ?? `HTTP ${res.status}`, err?.next ?? "");
  }
  return parsed as T;
}

export const get = <T,>(route: string) => api<T>("GET", route);
export const post = <T,>(route: string, body: unknown = {}) => api<T>("POST", route, body);
export const put = <T,>(route: string, body: unknown) => api<T>("PUT", route, body);
