/**
 * The checklist's rows, kept free of React so they are tested on their own: which rows a config
 * shows, which row a problem belongs on, which rows the user changed from the Agent's checklist,
 * what the page finds wrong with a number before the handler is asked, and which card of a
 * conversation is the one the user can still edit.
 */
import { METHOD_RATE_RANGE, readForm } from "./config-form.js";
import type { Field, FormValues } from "./config-form.js";
import type { LaunchDraft, Problem, WhyKey } from "./types.js";

export type RowKey = "model" | "dataset" | "method" | "learningRate" | "length" | "loraRank" | "batch" | "gpu" | "name" | "estimate";

/** The rows in order; LoRA rank only for a LoRA run. */
export function rowsFor(yaml: string): RowKey[] {
  const lora = readForm(yaml).method !== "full";
  return ["model", "dataset", "method", "learningRate", "length", ...(lora ? (["loraRank"] as const) : []), "batch", "gpu", "name", "estimate"];
}

/** The Agent's why for each row (the draft's `why` keys). */
export const WHY_OF: Record<RowKey, WhyKey | null> = {
  model: "model",
  dataset: "dataset",
  method: "method",
  learningRate: "learning_rate",
  length: "length",
  loraRank: "lora_rank",
  batch: "batch",
  gpu: "gpu",
  name: "name",
  estimate: null,
};

/** What a row holds, to tell whether it changed: numbers by value, GPUs in any order. */
function held(row: RowKey, f: FormValues, c: LaunchDraft): string {
  const num = (v: string) => (v.trim() !== "" && Number.isFinite(Number(v)) ? String(Number(v)) : v.trim());
  switch (row) {
    case "model":
      return f.model;
    case "dataset":
      return f.dataset;
    case "method":
      return `${f.method === "full" ? "full" : "lora"} ${f.stage}`;
    case "learningRate":
      return num(f.learningRate);
    case "length":
      return f.budget === "epochs" ? `epochs ${num(f.epochs)}` : `steps ${num(f.maxSteps)}`;
    case "loraRank":
      return `${num(f.loraRank)} ${num(f.loraAlpha)}`;
    case "batch":
      return `${num(f.batch)} × ${num(f.accumulation)}`;
    case "gpu":
      return [...c.gpus].sort((a, b) => a - b).join(",");
    case "name":
      return c.name.trim();
    case "estimate":
      return "";
  }
}

/**
 * The rows of `now` the user changed from the Agent's checklist (`suggested`). On these the
 * Agent's reason, given for another value, gives way to a note of the change
 * (「你改为 12 步（AI 原建议 10 步）」), while the card is edited and once its run started. A run
 * name the Agent left out, or one another run already took, was the page's to fill: no change.
 */
export function changedRows(suggested: LaunchDraft, now: LaunchDraft): Set<RowKey> {
  const before = readForm(suggested.yaml);
  const after = readForm(now.yaml);
  const out = new Set<RowKey>();
  for (const row of rowsFor(now.yaml)) {
    if (row === "name" && suggested.name.trim() === "") continue;
    if (held(row, before, suggested) !== held(row, after, now)) out.add(row);
  }
  return out;
}

/** The YAML keys each row edits. */
const KEYS: Partial<Record<RowKey, readonly string[]>> = {
  model: ["model_name_or_path"],
  dataset: ["dataset", "dataset_dir", "eval_dataset"],
  method: ["stage", "finetuning_type", "do_train"],
  learningRate: ["learning_rate"],
  length: ["num_train_epochs", "max_steps"],
  loraRank: ["lora_rank", "lora_alpha"],
  batch: ["per_device_train_batch_size", "gradient_accumulation_steps"],
};

/** The row a problem belongs on; null for one the card shows under its rows. */
export function rowOf(p: Problem): RowKey | null {
  switch (p.code) {
    case "bad_run_name":
    case "run_exists":
      return "name";
    case "no_gpu":
    case "unknown_gpu":
      return "gpu";
    case "model_id":
      return "model";
    case "unknown_dataset":
    case "builtin_needs_docker":
    case "dataset_dir":
      return "dataset";
    case "nothing_to_do":
      return "method";
  }
  if (p.key === undefined) return null;
  for (const [row, keys] of Object.entries(KEYS) as [RowKey, readonly string[]][]) if (keys.includes(p.key)) return row;
  return null;
}

/** A number the page refuses before asking the handler: the row, and the form field that holds it. */
export interface NumberIssue {
  row: RowKey;
  field: Field;
  whole: boolean;
}

const positive = (v: string) => v.trim() !== "" && Number.isFinite(Number(v)) && Number(v) > 0;
const whole = (v: string) => positive(v) && Number.isInteger(Number(v));

/**
 * The numbers in the config that are not numbers LlamaFactory takes: rates above 0, counts that
 * are whole. A key left out is fine where LlamaFactory has a default (learning rate, batch size,
 * accumulation).
 */
export function numberIssues(yaml: string): NumberIssue[] {
  const f = readForm(yaml);
  const out: NumberIssue[] = [];
  const unset = (v: string) => v.trim() === "";
  if (!unset(f.learningRate) && !positive(f.learningRate)) out.push({ row: "learningRate", field: "learningRate", whole: false });
  if (f.budget === "epochs" ? !positive(f.epochs) : !whole(f.maxSteps)) out.push({ row: "length", field: f.budget === "epochs" ? "epochs" : "maxSteps", whole: f.budget !== "epochs" });
  if (f.method !== "full" && !whole(f.loraRank)) out.push({ row: "loraRank", field: "loraRank", whole: true });
  if (f.method !== "full" && !unset(f.loraAlpha) && !positive(f.loraAlpha)) out.push({ row: "loraRank", field: "loraAlpha", whole: false });
  if (!unset(f.batch) && !whole(f.batch)) out.push({ row: "batch", field: "batch", whole: true });
  if (!unset(f.accumulation) && !whole(f.accumulation)) out.push({ row: "batch", field: "accumulation", whole: true });
  return out;
}

export type RateHint = "lora_low" | "lora_high" | "full_low" | "full_high";

/**
 * Whether the learning rate is outside the range the method usually trains in — LoRA 5e-5 to
 * 5e-4, a full fine-tune 5e-6 to 5e-5 — for a hint on its row, either way. A config that names no
 * method is LoRA (LlamaFactory's default); another method (`freeze`) gets no hint.
 */
export function rateHint(yaml: string): RateHint | null {
  const f = readForm(yaml);
  const rate = Number(f.learningRate);
  if (f.learningRate.trim() === "" || !Number.isFinite(rate) || rate <= 0) return null;
  if (f.method !== "lora" && f.method !== "full") return null;
  const [low, high] = METHOD_RATE_RANGE[f.method];
  return rate < low ? (`${f.method}_low` as const) : rate > high ? (`${f.method}_high` as const) : null;
}

/**
 * The rows whose Agent reason no longer applies to what the card shows: once the user switched
 * between LoRA and full, the reasons for the learning rate and the rank were written for the
 * other method, so the card hides them (a row the user changed says so instead, as before).
 */
export function staleReasons(suggested: LaunchDraft, now: LaunchDraft): Set<RowKey> {
  const full = (yaml: string) => readForm(yaml).method === "full";
  return full(suggested.yaml) !== full(now.yaml) ? new Set<RowKey>(["learningRate", "loraRank"]) : new Set<RowKey>();
}

/** How a turn's card shows: the one to edit and confirm, a started run's, or an older one folded away. */
export type CardMode = "live" | "started" | "older";

export interface CardTurn {
  key: string;
  status: "running" | "completed" | "failed";
  hasDraft: boolean;
  started: boolean;
}

/**
 * The mode of each card in a conversation, oldest turn first. A turn that started a run shows its
 * card read-only. Only the newest turn's card can be edited and confirmed — the newest turn that
 * did not fail, once it has ended with a draft — so an older card never starts a run the
 * conversation has moved past; the older ones fold away.
 */
export function cardModes(turns: readonly CardTurn[]): Map<string, CardMode> {
  const modes = new Map<string, CardMode>();
  const newest = [...turns].reverse().find((t) => t.status !== "failed");
  for (const t of turns) {
    if (!t.hasDraft) continue;
    if (t.started) modes.set(t.key, "started");
    else if (t === newest && t.status === "completed") modes.set(t.key, "live");
    else modes.set(t.key, "older");
  }
  return modes;
}
