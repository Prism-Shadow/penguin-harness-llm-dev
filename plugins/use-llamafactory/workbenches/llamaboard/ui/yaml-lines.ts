/**
 * The launch form's YAML, edited line by line so the user's comments, order and extra keys stay
 * as they wrote them: read the top-level `key: value` lines, set one key's value in place (or add
 * it to its `### section`), remove one. The handler checks the result with its own stricter
 * parser before a run starts (lib/config-check.ts); this only has to read what the form shows.
 */

export interface Line {
  key: string;
  /** The value as text, quotes removed, comment dropped. */
  value: string;
  /** 0-based index of the line. */
  index: number;
}

const KEY = /^([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*:(?:[ \t]+(.*))?$/;

function valueText(raw: string): string {
  const t = raw.trim();
  if (t.startsWith("'")) {
    const end = t.indexOf("'", 1);
    return (end > 0 ? t.slice(1, end) : t.slice(1)).replaceAll("''", "'");
  }
  if (t.startsWith('"')) {
    const end = t.indexOf('"', 1);
    return end > 0 ? t.slice(1, end) : t.slice(1);
  }
  const hash = t.search(/\s#/);
  return (hash >= 0 ? t.slice(0, hash) : t).trim();
}

/** The top-level keys and their values; a later duplicate wins, as YAML readers do. */
export function readLines(text: string): Map<string, Line> {
  const out = new Map<string, Line>();
  text.split(/\r?\n/).forEach((line, index) => {
    if (line === "" || /^[\s#]/.test(line)) return;
    const m = KEY.exec(line.trimEnd());
    if (m) out.set(m[1]!, { key: m[1]!, value: valueText(m[2] ?? ""), index });
  });
  return out;
}

/** Which `### section` a key the form writes belongs in. */
const SECTION: Record<string, string> = {
  model_name_or_path: "model",
  template: "model",
  enable_thinking: "model",
  trust_remote_code: "model",
  stage: "method",
  do_train: "method",
  finetuning_type: "method",
  lora_rank: "method",
  lora_alpha: "method",
  lora_target: "method",
  pref_beta: "method",
  pref_loss: "method",
  dataset_dir: "dataset",
  dataset: "dataset",
  cutoff_len: "dataset",
  max_samples: "dataset",
  per_device_train_batch_size: "train",
  gradient_accumulation_steps: "train",
  learning_rate: "train",
  num_train_epochs: "train",
  max_steps: "train",
  val_size: "eval",
  per_device_eval_batch_size: "eval",
  eval_strategy: "eval",
  eval_steps: "eval",
};

/** A value as YAML text: plain when it reads back the same, single-quoted otherwise. */
export function yamlValue(v: string): string {
  if (v === "") return "''";
  if (/^[A-Za-z0-9_./<>+-][^#:]*$/.test(v) && !/\s$/.test(v) && !/:\s/.test(v)) return v;
  return `'${v.replaceAll("'", "''")}'`;
}

/** The ` # comment` ending a `key: value` line (outside quotes), or null. */
function trailingComment(line: string): string | null {
  let quote: string | null = null;
  for (let i = line.indexOf(":") + 1; i < line.length; i++) {
    const c = line[i]!;
    if (quote !== null) {
      if (c === quote) quote = null;
    } else if (c === "'" || c === '"') quote = c;
    else if (c === "#" && /\s/.test(line[i - 1] ?? "")) return line.slice(i);
  }
  return null;
}

/** The text with `key` set to `value` (YAML text), or removed when `value` is null. */
export function setKey(text: string, key: string, value: string | null): string {
  const lines = text.split(/\r?\n/);
  const existing = readLines(text).get(key);
  if (existing !== undefined) {
    if (value === null) {
      lines.splice(existing.index, 1);
      return lines.join("\n");
    }
    const comment = trailingComment(lines[existing.index]!);
    lines[existing.index] = `${key}: ${value}${comment === null ? "" : ` ${comment}`}`;
    return lines.join("\n");
  }
  if (value === null) return text;
  const entry = `${key}: ${value}`;
  const section = SECTION[key];
  const header = section === undefined ? -1 : lines.findIndex((l) => l.trim().toLowerCase() === `### ${section}`);
  if (header < 0) {
    while (lines.length > 0 && lines[lines.length - 1]!.trim() === "") lines.pop();
    lines.push(entry, "");
    return lines.join("\n");
  }
  // The end of the section: before the next header, and before the blank lines leading to it.
  let end = header + 1;
  while (end < lines.length && !lines[end]!.startsWith("###")) end++;
  while (end > header + 1 && lines[end - 1]!.trim() === "") end--;
  lines.splice(end, 0, entry);
  return lines.join("\n");
}
