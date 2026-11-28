/** Input checks for the API: each one names the field it refuses and what it accepts. */
import { badRequest } from "./errors.js";

/** Run and checkpoint names: they become directory names and parts of a container name. */
export const NAME_RE = /^[a-z0-9][a-z0-9-]{0,39}$/;

export function object(value: unknown, what = "body"): Record<string, unknown> {
  if (value === null || value === undefined) return {};
  if (typeof value !== "object" || Array.isArray(value))
    throw badRequest("invalid_body", `${what} must be a JSON object`, "Send a JSON object.");
  return value as Record<string, unknown>;
}

export function name(value: unknown, field: string): string {
  if (typeof value !== "string" || !NAME_RE.test(value))
    throw badRequest(
      "invalid_name",
      `${field} must be 1-40 characters of a-z, 0-9 and '-', starting with a letter or digit`,
      `Pick another ${field}, for example "v2" or "full-lr1e-5".`,
    );
  return value;
}

export function optionalName(value: unknown, field: string): string | undefined {
  return value === undefined || value === null || value === "" ? undefined : name(value, field);
}

export function number(
  value: unknown,
  field: string,
  fallback: number,
  range: { min: number; max: number; integer?: boolean },
): number {
  if (value === undefined || value === null || value === "") return fallback;
  const n = typeof value === "string" ? Number(value) : value;
  if (typeof n !== "number" || !Number.isFinite(n) || n < range.min || n > range.max)
    throw badRequest(
      "invalid_number",
      `${field} must be a number from ${range.min} to ${range.max}`,
      `Send ${field} within that range.`,
    );
  if (range.integer && !Number.isInteger(n))
    throw badRequest("invalid_number", `${field} must be a whole number`, `Send a whole ${field}.`);
  return n;
}

export function choice<T extends string>(
  value: unknown,
  field: string,
  options: readonly T[],
  fallback: T,
): T {
  if (value === undefined || value === null || value === "") return fallback;
  if (typeof value !== "string" || !options.includes(value as T))
    throw badRequest(
      "invalid_choice",
      `${field} must be one of ${options.join(", ")}`,
      `Send one of: ${options.join(", ")}.`,
    );
  return value as T;
}

export function boolean(value: unknown, field: string, fallback: boolean): boolean {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== "boolean")
    throw badRequest("invalid_boolean", `${field} must be true or false`, `Send ${field} as a boolean.`);
  return value;
}

export function text(value: unknown, field: string, max: number): string {
  if (typeof value !== "string" || value.trim() === "" || value.length > max)
    throw badRequest(
      "invalid_text",
      `${field} must be a non-empty string of at most ${max} characters`,
      `Send ${field} as text.`,
    );
  return value;
}

/** An absolute path, for the settings that name a file or a directory. */
export function absolutePath(value: unknown, field: string): string {
  if (typeof value !== "string" || !value.startsWith("/") || value.includes("\0") || value.length > 1024)
    throw badRequest("invalid_path", `${field} must be an absolute path`, `Send ${field} as an absolute path.`);
  return value;
}
