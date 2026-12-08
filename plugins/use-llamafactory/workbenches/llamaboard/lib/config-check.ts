/**
 * The YAML a run starts with, checked before it is written.
 *
 * The launch form edits a LlamaFactory training YAML as text (the form and the Advanced editor are
 * two views of it). Before a run starts, the handler parses that text with a deliberately small
 * grammar — flat `key: scalar` lines, comments, one leading `---` — and refuses anything else
 * (nested mappings, lists, block scalars, anchors and tags, escapes in double quotes, a key twice)
 * so that what it checks is exactly what LlamaFactory's YAML reader will see.
 *
 * Then it places the run:
 * - `output_dir` is forced to the run's own folder, whatever the text said;
 * - `dataset_dir` must name the workbench's datasets folder (`<datasets>` in the form) or, for a
 *   Docker run, LlamaFactory's built-in demo data inside the image (`<builtin>`, `/app/data`);
 * - `model_name_or_path` is a Hugging Face id, which LlamaFactory downloads;
 * - no other value may be a path that leaves the run's folder (absolute, `~`, or with `..`),
 *   except a DeepSpeed config LlamaFactory ships in the image.
 *
 * The text is never interpolated into a command: it is written as the run's `config.yaml`, which
 * LlamaFactory reads itself (./launch-args.ts).
 */
import type { Problem } from "./types.js";

export type Scalar = string | number | boolean | null;

export interface Entry {
  key: string;
  value: Scalar;
  /** 1-based line number. */
  line: number;
}

/** The form's names for the two dataset folders a run may read. */
export const DATASETS_TOKEN = "<datasets>";
export const BUILTIN_TOKEN = "<builtin>";
/** LlamaFactory's demo data inside its Docker images. */
export const BUILTIN_DATA_DIR = "/app/data";
const DEEPSPEED_IN_IMAGE = /^\/app\/examples\/deepspeed\/[\w.-]+\.json$/;
export const HF_ID = /^[A-Za-z0-9][\w.-]{0,95}\/[A-Za-z0-9][\w.-]{0,95}$/;
const KEY = /^([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*:(?:[ \t]+(.*))?$/;
/** The largest YAML the workbench takes. */
export const MAX_YAML_BYTES = 64 * 1024;

const REQUIRED = ["model_name_or_path", "stage", "dataset", "template", "dataset_dir"] as const;
/** Keys the handler sets itself. */
const PLACED = new Set(["output_dir", "dataset_dir"]);

const TRUE = /^(?:true|True|TRUE|yes|Yes|YES|on|On|ON|y|Y)$/;
const FALSE = /^(?:false|False|FALSE|no|No|NO|off|Off|OFF|n|N)$/;
const NULL = /^(?:~|null|Null|NULL)$/;
const NUMBER = /^[-+]?(?:\d[\d_]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$/;

/** A plain scalar as YAML 1.1 types it, for the checks; the text itself is what is saved. */
function typed(text: string): Scalar {
  if (text === "" || NULL.test(text)) return null;
  if (TRUE.test(text)) return true;
  if (FALSE.test(text)) return false;
  if (NUMBER.test(text)) {
    const n = Number(text.replaceAll("_", ""));
    if (Number.isFinite(n)) return n;
  }
  return text;
}

/** The value part of a `key: value` line, or the problem with it. */
function scalar(raw: string): { value: Scalar } | { problem: Problem["code"] } {
  const text = raw.trim();
  if (text === "") return { value: null };
  const first = text[0]!;
  if (first === "'" || first === '"') {
    let i = 1;
    let out = "";
    for (; i < text.length; i++) {
      const c = text[i]!;
      if (first === '"' && c === "\\") return { problem: "escape" };
      if (c === first) {
        if (first === "'" && text[i + 1] === "'") {
          out += "'";
          i++;
          continue;
        }
        break;
      }
      out += c;
    }
    if (i >= text.length) return { problem: "syntax" };
    const rest = text.slice(i + 1).trim();
    if (rest !== "" && !rest.startsWith("#")) return { problem: "syntax" };
    return { value: out };
  }
  if (first === "[" || first === "{" || first === "|" || first === ">") return { problem: "nested" };
  if (first === "&" || first === "*" || first === "!") return { problem: "anchor" };
  if (first === "@" || first === "`" || first === "%") return { problem: "syntax" };
  const hash = text.search(/\s#/);
  const plain = (hash >= 0 ? text.slice(0, hash) : text).trim();
  if (plain.startsWith("#")) return { value: null };
  if (/:\s/.test(plain) || plain.endsWith(":")) return { problem: "syntax" };
  if (plain.startsWith("- ") || plain === "-") return { problem: "nested" };
  return { value: typed(plain) };
}

export function parseFlatYaml(text: string): { entries: Entry[]; problems: Problem[] } {
  const entries: Entry[] = [];
  const problems: Problem[] = [];
  if (Buffer.byteLength(text, "utf8") > MAX_YAML_BYTES) return { entries, problems: [{ code: "too_large" }] };
  const seen = new Set<string>();
  let started = false;
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    const n = i + 1;
    const trimmed = line.trim();
    if (trimmed === "" || trimmed.startsWith("#")) continue;
    if (trimmed === "---" || trimmed.startsWith("--- ")) {
      if (started) problems.push({ code: "multi_doc", line: n });
      started = true;
      continue;
    }
    if (trimmed === "...") {
      problems.push({ code: "multi_doc", line: n });
      continue;
    }
    started = true;
    if (/^[ \t]/.test(line) || trimmed.startsWith("- ") || trimmed === "-") {
      problems.push({ code: "nested", line: n });
      continue;
    }
    const m = KEY.exec(line.trimEnd());
    if (!m) {
      problems.push({ code: "syntax", line: n });
      continue;
    }
    const key = m[1]!;
    const got = scalar(m[2] ?? "");
    if ("problem" in got) {
      problems.push({ code: got.problem, line: n, key });
      continue;
    }
    if (seen.has(key)) {
      problems.push({ code: "duplicate", line: n, key });
      continue;
    }
    seen.add(key);
    entries.push({ key, value: got.value, line: n });
  }
  return { entries, problems };
}

/** A string value that would name a place outside the run's folder. */
export function leavesRun(value: string): boolean {
  return (
    value.startsWith("/") ||
    value.startsWith("~") ||
    value.startsWith("\\") ||
    /^[A-Za-z]:[\\/]/.test(value) ||
    value.split(/[\\/]/).includes("..")
  );
}

export interface Placement {
  runsRoot: string;
  run: string;
  datasetsDir: string;
  /** The run would start in Docker, whose image carries LlamaFactory's demo data. */
  builtin: boolean;
  /** The datasets the workbench's folder has; a `dataset` naming another is refused. */
  userDatasets: ReadonlySet<string>;
}

export interface Checked {
  problems: Problem[];
  /** The text to write as config.yaml, or null when there are problems. */
  saved: string | null;
  values: Map<string, Scalar>;
}

/** YAML single quotes: nothing is special inside but the quote itself, doubled. */
const quoted = (s: string) => `'${s.replaceAll("'", "''")}'`;

/** The text with `key`'s line replaced by `key: value`, or the line added at the end. */
function setLine(text: string, entry: Entry | undefined, key: string, value: string): string {
  const line = `${key}: ${value}`;
  if (entry === undefined) return `${text.replace(/\s*$/, "")}\n${line}\n`;
  const lines = text.split(/\r?\n/);
  lines[entry.line - 1] = line;
  return lines.join("\n");
}

function datasetDirOf(value: Scalar, p: Placement): "user" | "builtin" | null {
  if (typeof value !== "string") return null;
  if (value === DATASETS_TOKEN || value === p.datasetsDir) return "user";
  if (value === BUILTIN_TOKEN || value === BUILTIN_DATA_DIR) return "builtin";
  return null;
}

/** Checks the form's YAML for a run at `p`, and gives the text to save as its config.yaml. */
export function checkConfig(text: string, p: Placement): Checked {
  const { entries, problems } = parseFlatYaml(text);
  const values = new Map(entries.map((e) => [e.key, e.value] as const));
  const byKey = new Map(entries.map((e) => [e.key, e] as const));
  if (problems.some((x) => x.code === "too_large")) return { problems, saved: null, values };

  for (const key of REQUIRED) {
    const v = values.get(key);
    if (v === undefined || v === null || v === "") problems.push({ code: "missing", key });
  }
  if (![values.get("do_train"), values.get("do_eval"), values.get("do_predict")].some((v) => v === true)) problems.push({ code: "nothing_to_do" });

  const model = values.get("model_name_or_path");
  if (typeof model === "string" && model !== "" && (!HF_ID.test(model) || model.includes(".."))) {
    problems.push({ code: "model_id", key: "model_name_or_path", value: model, line: byKey.get("model_name_or_path")?.line });
  }

  const dirEntry = byKey.get("dataset_dir");
  const where = dirEntry === undefined ? null : datasetDirOf(dirEntry.value, p);
  if (dirEntry !== undefined && dirEntry.value !== null && where === null) {
    problems.push({ code: "dataset_dir", key: "dataset_dir", line: dirEntry.line });
  }
  if (where === "builtin" && !p.builtin) problems.push({ code: "builtin_needs_docker", key: "dataset_dir", line: dirEntry?.line });
  if (where === "user") {
    for (const key of ["dataset", "eval_dataset"]) {
      const v = values.get(key);
      if (typeof v !== "string") continue;
      for (const name of v.split(",").map((s) => s.trim()).filter((s) => s !== "")) {
        if (!p.userDatasets.has(name)) problems.push({ code: "unknown_dataset", key, value: name, line: byKey.get(key)?.line });
      }
    }
  }

  for (const e of entries) {
    if (PLACED.has(e.key) || e.key === "model_name_or_path" || typeof e.value !== "string") continue;
    if (e.key === "deepspeed" && p.builtin && DEEPSPEED_IN_IMAGE.test(e.value)) continue;
    if (leavesRun(e.value)) problems.push({ code: "path_value", key: e.key, line: e.line });
  }

  if (problems.length > 0) return { problems, saved: null, values };

  const runDir = `${p.runsRoot.replace(/\/+$/, "")}/${p.run}`;
  let saved = setLine(text, byKey.get("dataset_dir"), "dataset_dir", quoted(where === "builtin" ? BUILTIN_DATA_DIR : p.datasetsDir));
  // dataset_dir keeps its line, so the output_dir entry's line number still holds.
  saved = setLine(saved, byKey.get("output_dir"), "output_dir", quoted(runDir));
  if (!saved.endsWith("\n")) saved += "\n";
  return { problems, saved, values };
}

/**
 * A saved config.yaml as the launch form edits it: no output_dir (the handler sets it), and the
 * datasets folder and the image's demo data under their form names. A dataset_dir that is
 * neither stays as it is, and the form says so when the run is started again.
 */
export function toFormYaml(saved: string, datasetsDir: string): string {
  const { entries } = parseFlatYaml(saved);
  const lines = saved.split(/\r?\n/);
  for (const e of entries) {
    if (e.key === "output_dir") lines[e.line - 1] = "\u0000";
    else if (e.key === "dataset_dir" && typeof e.value === "string") {
      if (e.value === datasetsDir) lines[e.line - 1] = `dataset_dir: ${DATASETS_TOKEN}`;
      else if (e.value === BUILTIN_DATA_DIR) lines[e.line - 1] = `dataset_dir: ${BUILTIN_TOKEN}`;
    }
  }
  return lines.filter((l) => l !== "\u0000").join("\n");
}
