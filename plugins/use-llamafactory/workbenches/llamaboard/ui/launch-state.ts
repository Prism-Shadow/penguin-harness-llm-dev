/**
 * A checklist's values as the user edits them, kept free of React so it is tested on its own:
 * the config (its YAML), the run name, the GPUs, and which draft they opened from.
 *
 * - A checklist opens from a draft — an AI turn's, or a run's own (Retrain). A draft with no GPUs
 *   takes the first free one; a draft with no run name gets one from its model and method, made
 *   free against the runs there are, until the user types one.
 * - Every edit of a row goes through the form helpers (./config-form.ts), which write that one
 *   field into the YAML and leave the rest, so a key the Agent or the user added by hand survives
 *   every edit. The model takes its family's template along (Qwen3.5 → `qwen3_5`); the Advanced
 *   YAML can set another.
 * - The YAML may also be edited whole; the rows read it back.
 */
import { applyField, readForm } from "./config-form.js";
import type { Field, FormValues } from "./config-form.js";
import type { LaunchDraft } from "./types.js";

const RUN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

/** What a confirm sends: the config, the run name and the GPUs. */
export interface CardValues {
  yaml: string;
  name: string;
  gpus: number[];
}

export interface CardState {
  /** The draft it opened from: an assist id, or `retrain:<run>`. */
  key: string;
  yaml: string;
  /** The name the user typed; "" while it follows the model and method. */
  name: string;
  nameAuto: boolean;
  gpus: number[];
}

/** `qwen3.5-0.8b-lora`, made free against the runs there are. */
export function suggestName(yaml: string, taken: ReadonlySet<string>): string {
  const f = readForm(yaml);
  const tail = (f.model.split("/").pop() ?? "run").toLowerCase();
  const raw = `${tail}-${f.method === "full" ? "full" : "lora"}`.replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "");
  const base = RUN_NAME.test(raw) ? raw.slice(0, 100) : "run";
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) if (!taken.has(`${base}-${n}`)) return `${base}-${n}`;
}

/** The checklist of `draft`, as it opens. */
export function openCard(key: string, draft: LaunchDraft, freeGpu: number | null): CardState {
  return {
    key,
    yaml: draft.yaml,
    name: draft.name,
    nameAuto: draft.name === "",
    gpus: draft.gpus.length > 0 ? [...draft.gpus] : freeGpu !== null ? [freeGpu] : [],
  };
}

/** What a confirm of `s` sends, the name filled in when it follows the model. */
export function cardValues(s: CardState, taken: ReadonlySet<string>): CardValues {
  return { yaml: s.yaml, name: s.nameAuto ? suggestName(s.yaml, taken) : s.name, gpus: s.gpus };
}

/** `s` with one form field written into its YAML. */
export function editField<K extends Field>(s: CardState, field: K, value: FormValues[K]): CardState {
  return { ...s, yaml: applyField(s.yaml, field, value) };
}

/** `s` with its YAML replaced whole (the Advanced editor). */
export const editYaml = (s: CardState, yaml: string): CardState => ({ ...s, yaml });

/** `s` with the name the user typed; clearing it gives the name back to the model. */
export function editName(s: CardState, typed: string): CardState {
  const name = typed.trim();
  return { ...s, name, nameAuto: name === "" };
}

export const editGpus = (s: CardState, gpus: number[]): CardState => ({ ...s, gpus: [...gpus] });

/** Whether a stored value is a checklist's state (an older page's draft is not). */
export function isCardState(v: unknown): v is CardState {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return (
    typeof o.key === "string" &&
    typeof o.yaml === "string" &&
    typeof o.name === "string" &&
    typeof o.nameAuto === "boolean" &&
    Array.isArray(o.gpus) &&
    o.gpus.every((g) => typeof g === "number" && Number.isInteger(g) && g >= 0)
  );
}
