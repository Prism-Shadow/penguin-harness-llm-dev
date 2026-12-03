/** The page's calls to its handler: GET, relative to the page, JSON; a refusal throws ApiFailure. */
import type { ApiErrorBody } from "./types.js";

export class ApiFailure extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

export async function get<T>(route: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`../api${route}`, { cache: "no-store" });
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
    const err = (parsed as { error?: ApiErrorBody } | null)?.error;
    throw new ApiFailure(res.status, err?.code ?? "http_error", err?.message ?? `HTTP ${res.status}`);
  }
  return parsed as T;
}

export const runPath = (run: string, rest = "") => `/runs/${encodeURIComponent(run)}${rest}`;
