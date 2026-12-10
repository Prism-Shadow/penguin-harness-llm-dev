/**
 * The launch form and its YAML, two views of one config. The YAML text is the truth — it is what
 * the Advanced editor shows and what is saved as the run's config.yaml — and the form is read
 * from it (`readForm`) and writes into it one field at a time (`applyField`), touching only the
 * keys that field owns, so a key the user added by hand survives every form edit.
 *
 * `dataset_dir` takes two form names: `<datasets>` (the workbench's datasets folder) and
 * `<builtin>` (LlamaFactory's demo data in its Docker image); the handler turns them into paths.
 * `output_dir` never appears: the handler sets it to the run's own folder.
 */
import { guessTemplate } from "./model-templates.js";
import { readLines, setKey, yamlValue } from "./yaml-lines.js";

export const DATASETS_TOKEN = "<datasets>";
export const BUILTIN_TOKEN = "<builtin>";

export type Stage = "sft" | "dpo" | "pt";
export type Method = "lora" | "full";

export interface FormValues {
  model: string;
  template: string;
  /** `enable_thinking: false` is set. */
  noThinking: boolean;
  /** `<builtin>:<name>` or `<datasets>:<name>`, the dataset and its folder in one; "" when unset. */
  dataset: string;
  stage: string;
  method: string;
  loraRank: string;
  /** "" when the YAML sets none (LlamaFactory then uses 2 × rank). */
  loraAlpha: string;
  learningRate: string;
  budget: "epochs" | "steps";
  epochs: string;
  maxSteps: string;
  cutoff: string;
  batch: string;
  accumulation: string;
  /** "0" when there is no eval split. */
  valSize: string;
}

export const DEFAULT_YAML = `### model
model_name_or_path: Qwen/Qwen3.5-0.8B
template: qwen3_5
enable_thinking: false

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all

### dataset
dataset_dir: ${BUILTIN_TOKEN}
dataset: alpaca_en_demo
cutoff_len: 1024
max_samples: 1000
preprocessing_num_workers: 4

### output
logging_steps: 1
save_steps: 500
plot_loss: true
report_to: none

### train
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 3
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true

### eval
val_size: 0.1
per_device_eval_batch_size: 4
eval_strategy: steps
eval_steps: 50
`;

export function readForm(yaml: string): FormValues {
  const lines = readLines(yaml);
  const get = (key: string) => lines.get(key)?.value ?? "";
  const dir = get("dataset_dir");
  const dataset = get("dataset");
  const val = get("val_size");
  return {
    model: get("model_name_or_path"),
    template: get("template"),
    noThinking: /^(?:false|False|FALSE|no|No|off)$/.test(get("enable_thinking")),
    dataset: dataset === "" ? "" : `${dir === DATASETS_TOKEN || dir === BUILTIN_TOKEN ? dir : "?"}:${dataset}`,
    stage: get("stage") || "sft",
    method: get("finetuning_type") || "lora",
    loraRank: get("lora_rank") || "16",
    loraAlpha: get("lora_alpha"),
    learningRate: get("learning_rate"),
    budget: lines.has("max_steps") && !lines.has("num_train_epochs") ? "steps" : "epochs",
    epochs: get("num_train_epochs") || "3",
    maxSteps: get("max_steps") || "100",
    cutoff: get("cutoff_len"),
    batch: get("per_device_train_batch_size"),
    accumulation: get("gradient_accumulation_steps"),
    valSize: val === "" ? "0" : val,
  };
}

const positive = (v: string) => Number.isFinite(Number(v)) && Number(v) > 0;

/** How often to evaluate: about six times over a run of `steps`, else every 50 steps. */
function evalSteps(f: FormValues): string {
  if (f.budget === "steps" && positive(f.maxSteps)) return String(Math.max(5, Math.round(Number(f.maxSteps) / 6)));
  return "50";
}

export type Field = keyof FormValues;

/**
 * The learning rate each method usually trains at: LoRA about ten times a full fine-tune's. A
 * method switch moves the rate by that factor (`rescaleRate`).
 */
export const METHOD_RATE: Readonly<Record<Method, number>> = { lora: 1e-4, full: 1e-5 };

/** The range each method usually trains in, half to five times its usual rate (the prompts say the same). */
export const METHOD_RATE_RANGE: Readonly<Record<Method, readonly [number, number]>> = { lora: [5e-5, 5e-4], full: [5e-6, 5e-5] };

/** A rate as YAML 1.1 reads a float: `1.0e-4`, never `1e-4`, which PyYAML takes for a string. */
export function formatRate(rate: number): string {
  const [mantissa = "0", exponent = "0"] = Number(rate.toPrecision(3)).toExponential().split("e");
  return `${mantissa.includes(".") ? mantissa : `${mantissa}.0`}e${exponent.startsWith("-") || exponent.startsWith("+") ? exponent : `+${exponent}`}`;
}

/** `rate` moved from one method's usual rate to the other's; null when it is no number above 0. */
export function rescaleRate(rate: string, from: Method, to: Method): string | null {
  const r = Number(rate);
  if (rate.trim() === "" || !Number.isFinite(r) || r <= 0) return null;
  return formatRate((r * METHOD_RATE[to]) / METHOD_RATE[from]);
}

export interface ApplyOptions {
  /** The user chose the template themselves: a new model does not take its own along. */
  keepTemplate?: boolean;
  /**
   * Config keys the user or their request set themselves (`learning_rate`, `lora_alpha`): the
   * form never moves them along with another field.
   */
  pinned?: ReadonlySet<string>;
}

/**
 * The YAML with one form field changed to `value`. The model takes its template along unless
 * `keepTemplate`. A switch between LoRA and full moves the learning rate by the methods' factor
 * (1e-4 ↔ 1e-5), and a new LoRA rank takes alpha to twice the rank when alpha was twice the old
 * one — each unless the key is `pinned`.
 */
export function applyField<K extends Field>(yaml: string, field: K, value: FormValues[K], opts: ApplyOptions = {}): string {
  const before = readForm(yaml);
  const now = { ...before, [field]: value } as FormValues;
  const pinned = opts.pinned ?? new Set<string>();
  let y = yaml;
  const set = (key: string, v: string | null) => {
    y = setKey(y, key, v === null ? null : yamlValue(v));
  };
  switch (field) {
    case "model": {
      set("model_name_or_path", now.model);
      const guess = opts.keepTemplate ? null : guessTemplate(now.model);
      if (guess !== null) {
        set("template", guess.template);
        set("enable_thinking", guess.noThinking ? "false" : null);
      }
      break;
    }
    case "template":
      set("template", now.template);
      break;
    case "noThinking":
      set("enable_thinking", now.noThinking ? "false" : null);
      break;
    case "dataset": {
      const at = now.dataset.indexOf(":");
      const dir = at > 0 ? now.dataset.slice(0, at) : "";
      const name = at > 0 ? now.dataset.slice(at + 1) : now.dataset;
      if (dir === DATASETS_TOKEN || dir === BUILTIN_TOKEN) set("dataset_dir", dir);
      set("dataset", name === "" ? null : name);
      break;
    }
    case "stage":
      set("stage", now.stage);
      set("do_train", "true");
      set("pref_beta", now.stage === "dpo" ? "0.1" : null);
      set("pref_loss", now.stage === "dpo" ? "sigmoid" : null);
      break;
    case "method": {
      set("finetuning_type", now.method);
      if (now.method === "lora") {
        const rank = positive(now.loraRank) ? now.loraRank : "16";
        const has = readLines(y);
        set("lora_rank", rank);
        if (!has.has("lora_alpha")) set("lora_alpha", String(Number(rank) * 2));
        if (!has.has("lora_dropout")) set("lora_dropout", "0.05");
        if (!has.has("lora_target")) set("lora_target", "all");
      } else {
        for (const key of ["lora_rank", "lora_alpha", "lora_target", "lora_dropout"]) set(key, null);
      }
      const from = before.method === "lora" || before.method === "full" ? before.method : null;
      const to = now.method === "lora" || now.method === "full" ? now.method : null;
      if (from !== null && to !== null && from !== to && !pinned.has("learning_rate")) {
        const moved = rescaleRate(before.learningRate, from, to);
        if (moved !== null) set("learning_rate", moved);
      }
      break;
    }
    case "loraRank": {
      set("lora_rank", now.loraRank);
      const alphaWasDefault = before.loraAlpha === "" || Number(before.loraAlpha) === 2 * Number(before.loraRank);
      if (positive(now.loraRank) && alphaWasDefault && !pinned.has("lora_alpha")) set("lora_alpha", String(Number(now.loraRank) * 2));
      break;
    }
    case "loraAlpha":
      set("lora_alpha", now.loraAlpha || null);
      break;
    case "learningRate":
      set("learning_rate", now.learningRate || null);
      break;
    case "budget":
    case "epochs":
    case "maxSteps":
      if (now.budget === "steps") {
        set("max_steps", now.maxSteps);
        set("num_train_epochs", null);
      } else {
        set("num_train_epochs", now.epochs);
        set("max_steps", null);
      }
      if (readLines(y).has("eval_steps")) set("eval_steps", evalSteps(now));
      break;
    case "cutoff":
      set("cutoff_len", now.cutoff || null);
      break;
    case "batch":
      set("per_device_train_batch_size", now.batch || null);
      break;
    case "accumulation":
      set("gradient_accumulation_steps", now.accumulation || null);
      break;
    case "valSize":
      if (positive(now.valSize)) {
        set("val_size", now.valSize);
        if (!readLines(y).has("per_device_eval_batch_size")) set("per_device_eval_batch_size", now.batch || "4");
        set("eval_strategy", "steps");
        if (!readLines(y).has("eval_steps")) set("eval_steps", evalSteps(now));
      } else {
        for (const key of ["val_size", "eval_strategy", "eval_steps", "per_device_eval_batch_size"]) set(key, null);
      }
      break;
  }
  return y;
}
