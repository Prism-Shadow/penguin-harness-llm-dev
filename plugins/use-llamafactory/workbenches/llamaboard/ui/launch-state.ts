/**
 * The launch page's draft as a small state machine, kept free of React so it is tested on its
 * own: the config being prepared, where it came from, which fields the last AI draft changed,
 * and which AI drafts have already been taken.
 *
 * - A draft (Retrain, an AI configuration, an AI fix) replaces the form whole.
 * - An AI draft fills the form once: its id is remembered, so reopening the page, or a late
 *   answer from an assist the user has since moved past, never fills the form again. Taking a
 *   Retrain or a fix supersedes the configure assist that was showing.
 * - The fields an AI draft changed are marked until the user edits them.
 */
import { DEFAULT_YAML, readForm } from "./config-form.js";
import type { LaunchDraft } from "./types.js";

/** The decisions the plan summary shows, each a card with its own editor. */
export type PlanKey = "model" | "dataset" | "method" | "length" | "gpu" | "name";
/** The settings under 「更多参数」. */
export type MoreKey = "template" | "noThinking" | "loraRank" | "learningRate" | "cutoff" | "batch" | "accumulation" | "valSize";
export type MarkKey = PlanKey | MoreKey;

export const PLAN_KEYS: readonly PlanKey[] = ["model", "dataset", "method", "length", "gpu", "name"];
export const MORE_KEYS: readonly MoreKey[] = ["template", "noThinking", "loraRank", "learningRate", "cutoff", "batch", "accumulation", "valSize"];

export type Origin = { kind: "run"; run: string } | { kind: "ai"; assist: string } | { kind: "fix"; assist: string } | null;

export interface LaunchState {
  yaml: string;
  name: string;
  /** The name follows the model and method until the user types one. */
  nameAuto: boolean;
  gpus: number[];
  /** The user (or a draft) chose the template; a new model then leaves it alone. */
  templateManual: boolean;
  origin: Origin;
  /** What the last AI draft changed, until the user edits it. */
  marks: MarkKey[];
  /** AI drafts already taken (or superseded), newest last. */
  applied: string[];
}

const KEEP_APPLIED = 30;

export const freshState = (gpus: number[] = []): LaunchState => ({
  yaml: DEFAULT_YAML,
  name: "",
  nameAuto: true,
  gpus,
  templateManual: false,
  origin: null,
  marks: [],
  applied: [],
});

type Values = Pick<LaunchState, "yaml" | "name" | "gpus">;

/** The plan and settings that differ between two drafts. */
export function changedFields(before: Values, after: Values): MarkKey[] {
  const a = readForm(before.yaml);
  const b = readForm(after.yaml);
  const length = (f: typeof a) => (f.budget === "epochs" ? `e${f.epochs}` : `s${f.maxSteps}`);
  const out: MarkKey[] = [];
  if (a.model !== b.model) out.push("model");
  if (a.dataset !== b.dataset) out.push("dataset");
  if (a.method !== b.method || a.stage !== b.stage) out.push("method");
  if (length(a) !== length(b)) out.push("length");
  if (before.gpus.join(",") !== after.gpus.join(",")) out.push("gpu");
  if (before.name !== after.name && after.name !== "") out.push("name");
  for (const key of MORE_KEYS) if (a[key] !== b[key]) out.push(key);
  return out;
}

const remember = (applied: readonly string[], ...ids: (string | null | undefined)[]) =>
  [...applied, ...ids.filter((id): id is string => typeof id === "string" && !applied.includes(id))].slice(-KEEP_APPLIED);

/** What an AI draft marks: what it changed, plus what an AI draft just before it marked and the user left alone. */
function marksAfter(s: LaunchState, next: Values, kind: "ai" | "fix"): MarkKey[] {
  const changed = changedFields(s, next);
  if (kind !== "ai" || s.origin?.kind !== "ai") return changed;
  return [...new Set([...s.marks, ...changed])];
}

/**
 * The state with `draft` in the form. An AI draft already taken leaves the state as it is.
 * `supersede` names an assist whose draft must never fill the form after this one.
 */
export function takeDraft(s: LaunchState, draft: LaunchDraft, origin: Origin, supersede: string | null = null): LaunchState {
  const assist = origin !== null && origin.kind !== "run" ? origin.assist : null;
  if (assist !== null && s.applied.includes(assist)) return s;
  const next: Values = { yaml: draft.yaml, name: draft.name, gpus: draft.gpus.length > 0 ? [...draft.gpus] : s.gpus };
  return {
    ...next,
    nameAuto: draft.name === "",
    templateManual: true,
    origin,
    marks: origin?.kind === "ai" || origin?.kind === "fix" ? marksAfter(s, next, origin.kind) : [],
    applied: remember(s.applied, assist, supersede),
  };
}

/** The state after the user changed it: the marks of whatever changed go. */
export function editState(s: LaunchState, patch: Partial<Pick<LaunchState, "yaml" | "name" | "nameAuto" | "gpus" | "templateManual">>): LaunchState {
  const next = { ...s, ...patch };
  const touched = new Set(changedFields(s, next));
  if (patch.name !== undefined && patch.name !== s.name) touched.add("name");
  return touched.size === 0 ? next : { ...next, marks: s.marks.filter((m) => !touched.has(m)) };
}

/** Back to the defaults, keeping the GPUs and what has been taken. */
export function resetState(s: LaunchState): LaunchState {
  return { ...freshState(s.gpus), applied: s.applied };
}

/** Whether a stored value is a launch state (an older page's draft is not). */
export function isLaunchState(v: unknown): v is LaunchState {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return (
    typeof o.yaml === "string" &&
    typeof o.name === "string" &&
    typeof o.nameAuto === "boolean" &&
    Array.isArray(o.gpus) &&
    typeof o.templateManual === "boolean" &&
    Array.isArray(o.marks) &&
    Array.isArray(o.applied)
  );
}
