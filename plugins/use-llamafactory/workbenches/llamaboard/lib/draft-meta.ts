/**
 * What an assist writes beside its draft config, `drafts/<id>.json`, read back for the page: the
 * run name and GPUs it picked, its summary for the user, one plain line of why for each checklist
 * row, how long the run should take, and which config keys the user's request set.
 *
 * The Agent wrote it, so every field is checked: text only, control characters gone, on one line,
 * capped. A why that is too long or not a string is dropped, not cut (a cut reason reads as a
 * wrong one); keys the checklist has no row for are dropped too.
 */
import type { DraftWhy, WhyKey } from "./types.js";

export const WHY_KEYS: readonly WhyKey[] = ["model", "dataset", "method", "learning_rate", "length", "lora_rank", "batch", "gpu", "name"];
export const WHY_CAP = 120;
export const ESTIMATE_CAP = 60;
const SUMMARY_CAP = 600;
/** A config key as `asked` may name one, and how many it may name. */
const CONFIG_KEY = /^[a-z][a-z0-9_]{0,63}$/;
const ASKED_CAP = 32;

const CONTROL = /[\u0000-\u0008\u000b-\u001f\u007f]/g;

export interface DraftMeta {
  /** The run name it picked, unchecked ("" when there is none). */
  name: string;
  gpus: number[];
  summary: string | null;
  why: DraftWhy;
  estimate: string | null;
  /** The config keys the user's request set in so many words; the checklist keeps them. */
  asked: string[];
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** A summary as the page shows it: text only, one paragraph of a few lines at most. */
export function cleanSummary(v: unknown): string | null {
  if (typeof v !== "string") return null;
  const text = v.replace(CONTROL, "").replace(/\s*\n\s*/g, " ").trim();
  if (text === "") return null;
  return text.length > SUMMARY_CAP ? `${text.slice(0, SUMMARY_CAP - 1)}…` : text;
}

/** A short line of text within `cap` characters, or null. */
function line(v: unknown, cap: number): string | null {
  if (typeof v !== "string") return null;
  const text = v.replace(CONTROL, "").replace(/\s+/g, " ").trim();
  return text !== "" && text.length <= cap ? text : null;
}

export function cleanWhy(v: unknown): DraftWhy {
  const out: DraftWhy = {};
  if (!isObject(v)) return out;
  for (const key of WHY_KEYS) {
    const text = line(v[key], WHY_CAP);
    if (text !== null) out[key] = text;
  }
  return out;
}

export const cleanEstimate = (v: unknown): string | null => line(v, ESTIMATE_CAP);

/** The config keys of `asked`: names only, each once, at most ASKED_CAP; anything else is dropped. */
export function cleanAsked(v: unknown): string[] {
  if (!Array.isArray(v)) return [];
  return [...new Set(v.filter((k): k is string => typeof k === "string" && CONFIG_KEY.test(k)))].slice(0, ASKED_CAP);
}

/** The meta file's fields, each checked; anything that is not an object reads as empty. */
export function readMeta(raw: unknown): DraftMeta {
  const m = isObject(raw) ? raw : {};
  return {
    name: typeof m.name === "string" ? m.name : "",
    gpus: Array.isArray(m.gpus) ? m.gpus.filter((g): g is number => typeof g === "number" && Number.isInteger(g) && g >= 0) : [],
    summary: cleanSummary(m.summary),
    why: cleanWhy(m.why),
    estimate: cleanEstimate(m.estimate),
    asked: cleanAsked(m.asked),
  };
}
