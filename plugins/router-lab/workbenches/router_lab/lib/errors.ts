/**
 * Every refusal the API answers: an HTTP status, a stable code, a message and the next step,
 * so the page can show it and the Agent can act on it without guessing.
 */
import type { ApiErrorBody } from "./types.js";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly next: string,
  ) {
    super(message);
    this.name = "ApiError";
  }

  body(): ApiErrorBody {
    return { code: this.code, message: this.message, next: this.next };
  }
}

export const badRequest = (code: string, message: string, next: string): ApiError =>
  new ApiError(400, code, message, next);

export const notFound = (code: string, message: string, next: string): ApiError =>
  new ApiError(404, code, message, next);

export const conflict = (code: string, message: string, next: string): ApiError =>
  new ApiError(409, code, message, next);

/** What an unexpected error turns into: its message, never a stack. */
export function asErrorBody(error: unknown): ApiErrorBody {
  if (error instanceof ApiError) return error.body();
  const message = error instanceof Error ? error.message : String(error);
  return { code: "internal", message, next: "Read the job log or the server log, then retry." };
}
