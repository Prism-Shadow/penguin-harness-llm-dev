/**
 * The datasets a run may read: a few of LlamaFactory's own demo datasets (inside its Docker
 * image), and the user's under the work folder's datasets folder, `<work folder>/datasets/`,
 * with its own `dataset_info.json` — the registry LlamaFactory reads a dataset by name from.
 *
 * The usual way in is the Agent: asked from the launch page's conversation, it fetches or
 * prepares the data, writes the file into the folder and registers it (`register`, which the
 * Skill's helper calls). A file uploaded from the launch form takes the same path: detected as
 * alpaca, ShareGPT, OpenAI messages, preference pairs or plain text, counted, written into the
 * folder and registered with the columns that format needs. A file the Agent left unregistered
 * shows up too, and is registered when a run first uses it. Nothing here reads outside the
 * folder or through a link.
 */
import fs from "node:fs";
import path from "node:path";
import { isRealDir, readJson, readRange, regularFile } from "./safe-fs.js";
import type { Found } from "./safe-fs.js";
import { writeWhole } from "./safe-write.js";
import type { DatasetFormat, DatasetInfo, DatasetPreview } from "./types.js";

export const INFO_FILE = "dataset_info.json";
/** The largest file the launch form uploads; a larger one is the Agent's to put in the folder. */
export const UPLOAD_LIMIT_BYTES = 20 * 1024 * 1024;
const INFO_CAP = 1024 * 1024;
/** How much of a file is read to tell its format and show samples. */
const HEAD_CAP = 1024 * 1024;
/** Files up to this size are read whole to count their rows. */
const COUNT_CAP = 64 * 1024 * 1024;
const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const SAMPLE_CAP = 200;

/** LlamaFactory's demo datasets the form offers (its `data/` folder, `/app/data` in the image). */
export const BUILTIN_DATASETS: readonly DatasetInfo[] = [
  { name: "alpaca_en_demo", source: "builtin", file: null, format: "alpaca", rows: 1000, stages: ["sft"] },
  { name: "alpaca_zh_demo", source: "builtin", file: null, format: "alpaca", rows: 1000, stages: ["sft"] },
  { name: "identity", source: "builtin", file: null, format: "alpaca", rows: 91, stages: ["sft"] },
  { name: "dpo_en_demo", source: "builtin", file: null, format: "preference", rows: 300, stages: ["dpo"] },
  { name: "dpo_zh_demo", source: "builtin", file: null, format: "preference", rows: 300, stages: ["dpo"] },
  { name: "c4_demo", source: "builtin", file: null, format: "text", rows: 300, stages: ["pt"] },
];

const STAGES: Record<DatasetFormat, string[]> = {
  alpaca: ["sft"],
  sharegpt: ["sft"],
  openai: ["sft"],
  preference: ["dpo"],
  text: ["pt"],
};

export type UploadError = "too_large" | "bad_name" | "not_json" | "empty" | "unknown_format" | "no_file" | "name_taken";

export class DatasetError extends Error {
  constructor(readonly code: UploadError) {
    super(code);
  }
}

type Row = Record<string, unknown>;
const isObject = (v: unknown): v is Row => typeof v === "object" && v !== null && !Array.isArray(v);
const text = (v: unknown): string => (typeof v === "string" ? v : v === undefined || v === null ? "" : JSON.stringify(v));
const clip = (s: string) => (s.length > SAMPLE_CAP ? `${s.slice(0, SAMPLE_CAP)}…` : s);

interface Detected {
  format: DatasetFormat;
  /** The dataset_info.json entry, without file_name. */
  entry: Row;
}

/** The format of a dataset from its first rows, and the registry entry it needs; null when it is none of them. */
export function detectFormat(rows: readonly Row[]): Detected | null {
  const first = rows[0];
  if (first === undefined) return null;
  const has = (k: string) => rows.every((r) => k in r);
  const system = has("system") ? { system: "system" } : {};
  if (Array.isArray(first.messages) && has("messages")) {
    return {
      format: "openai",
      entry: {
        formatting: "sharegpt",
        columns: { messages: "messages", ...system },
        tags: { role_tag: "role", content_tag: "content", user_tag: "user", assistant_tag: "assistant", system_tag: "system" },
      },
    };
  }
  if (Array.isArray(first.conversations) && has("conversations")) {
    const turn = (first.conversations as unknown[]).find(isObject);
    const roleTag = turn && "role" in turn ? "role" : "from";
    const contentTag = turn && "content" in turn ? "content" : "value";
    const roles = new Set((first.conversations as unknown[]).filter(isObject).map((t) => text(t[roleTag])));
    const user = roles.has("user") ? "user" : "human";
    const assistant = roles.has("assistant") ? "assistant" : "gpt";
    const tags = { role_tag: roleTag, content_tag: contentTag, user_tag: user, assistant_tag: assistant, system_tag: "system" };
    if (has("chosen") && has("rejected")) {
      return { format: "preference", entry: { ranking: true, formatting: "sharegpt", columns: { messages: "conversations", chosen: "chosen", rejected: "rejected", ...system }, tags } };
    }
    return { format: "sharegpt", entry: { formatting: "sharegpt", columns: { messages: "conversations", ...system }, tags } };
  }
  if (typeof first.instruction === "string" && has("instruction")) {
    const query = has("input") ? { query: "input" } : {};
    if (has("chosen") && has("rejected")) {
      return { format: "preference", entry: { ranking: true, columns: { prompt: "instruction", ...query, chosen: "chosen", rejected: "rejected", ...system } } };
    }
    if (has("output")) {
      const history = has("history") ? { history: "history" } : {};
      return { format: "alpaca", entry: { columns: { prompt: "instruction", ...query, response: "output", ...system, ...history } } };
    }
  }
  if (typeof first.text === "string" && has("text")) return { format: "text", entry: { columns: { prompt: "text" } } };
  return null;
}

/** A row as a short [input, output] pair for the preview. */
function sample(format: DatasetFormat, row: Row): [string, string] {
  const turns = (key: string, roleTag: string, contentTag: string) => {
    const list = Array.isArray(row[key]) ? (row[key] as unknown[]).filter(isObject) : [];
    const user = list.find((t) => ["user", "human"].includes(text(t[roleTag])));
    const bot = list.find((t) => ["assistant", "gpt"].includes(text(t[roleTag])));
    return [text(user?.[contentTag]), text(bot?.[contentTag])] as const;
  };
  switch (format) {
    case "alpaca":
      return [clip(`${text(row.instruction)}${row.input ? `\n${text(row.input)}` : ""}`), clip(text(row.output))];
    case "openai": {
      const [u, a] = turns("messages", "role", "content");
      return [clip(u), clip(a)];
    }
    case "sharegpt": {
      const conv = Array.isArray(row.conversations) ? (row.conversations as unknown[]).find(isObject) : undefined;
      const [u, a] = conv && "role" in conv ? turns("conversations", "role", "content") : turns("conversations", "from", "value");
      return [clip(u), clip(a)];
    }
    case "preference": {
      const prompt = typeof row.instruction === "string" ? row.instruction : turns("conversations", "from", "value")[0];
      const chosen = isObject(row.chosen) ? text(row.chosen.value ?? row.chosen.content) : text(row.chosen);
      return [clip(prompt), clip(chosen)];
    }
    case "text":
      return [clip(text(row.text)), ""];
  }
}

/** The rows of a JSON array or JSONL text; `complete` false when only a head was given and the tail was cut. */
export function parseRows(body: string, jsonl: boolean, complete = true): Row[] | null {
  const textBody = body.replace(/^﻿/, "");
  if (!jsonl) {
    if (!complete) return null;
    try {
      const v = JSON.parse(textBody) as unknown;
      return Array.isArray(v) && v.every(isObject) ? (v as Row[]) : null;
    } catch {
      return null;
    }
  }
  const lines = textBody.split("\n");
  if (!complete) lines.pop();
  const rows: Row[] = [];
  for (const line of lines) {
    if (line.trim() === "") continue;
    try {
      const v = JSON.parse(line) as unknown;
      if (!isObject(v)) return null;
      rows.push(v);
    } catch {
      return null;
    }
  }
  return rows;
}

interface FileFacts {
  size: number;
  mtimeMs: number;
  format: DatasetFormat | null;
  rows: number | null;
  entry: Row | null;
  samples: [string, string][];
}

export class Datasets {
  private readonly facts = new Map<string, FileFacts>();

  constructor(readonly dir: string) {}

  /** The registry, or an empty one when it is missing, too large, not an object, or a link. */
  private info(): Record<string, Row> {
    const found = regularFile(this.dir, INFO_FILE);
    const v = found === null ? null : readJson(found, INFO_CAP);
    if (!isObject(v)) return {};
    const out: Record<string, Row> = {};
    for (const [name, entry] of Object.entries(v)) if (isObject(entry)) out[name] = entry;
    return out;
  }

  private files(): string[] {
    const names: string[] = [];
    if (!isRealDir(this.dir)) return [];
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(this.dir, { withFileTypes: true });
    } catch {
      return [];
    }
    for (const e of entries) if (e.isFile() && /\.jsonl?$/i.test(e.name) && e.name !== INFO_FILE) names.push(e.name);
    return names.sort();
  }

  /** What one file holds, read from its head (and counted whole when it is not too large). */
  private read(file: string): FileFacts | null {
    const found = regularFile(this.dir, file);
    if (found === null) return null;
    const cached = this.facts.get(file);
    if (cached && cached.size === found.stat.size && cached.mtimeMs === found.stat.mtimeMs) return cached;
    const facts = inspect(found, /\.jsonl$/i.test(file));
    this.facts.set(file, facts);
    return facts;
  }

  /** Every dataset of the folder: the registered ones, then files not yet registered. */
  list(): DatasetInfo[] {
    const info = this.info();
    const out: DatasetInfo[] = [];
    const registeredFiles = new Set<string>();
    for (const [name, entry] of Object.entries(info)) {
      if (!NAME.test(name)) continue;
      const file = typeof entry.file_name === "string" ? entry.file_name : null;
      if (file !== null) {
        if (path.basename(file) !== file) continue;
        const facts = this.read(file);
        if (facts === null) continue;
        registeredFiles.add(file);
        const format = facts.format;
        out.push({ name, source: "user", file, format, rows: facts.rows, stages: format ? STAGES[format] : ["sft"] });
      } else if (typeof entry.hf_hub_url === "string") {
        out.push({ name, source: "user", file: null, format: null, rows: null, stages: entry.ranking === true ? ["dpo"] : ["sft"] });
      }
    }
    const taken = new Set(out.map((d) => d.name));
    for (const file of this.files()) {
      if (registeredFiles.has(file)) continue;
      const name = file.replace(/\.jsonl?$/i, "");
      if (!NAME.test(name) || taken.has(name)) continue;
      const facts = this.read(file);
      if (facts === null || facts.format === null) continue;
      out.push({ name, source: "user", file, format: facts.format, rows: facts.rows, stages: STAGES[facts.format], unregistered: true });
    }
    return out;
  }

  names(): Set<string> {
    return new Set(this.list().map((d) => d.name));
  }

  /** Registers the named datasets that are files without an entry yet. */
  ensureRegistered(names: readonly string[]): void {
    const pending = this.list().filter((d) => d.unregistered && names.includes(d.name));
    if (pending.length === 0) return;
    const info = this.info();
    for (const d of pending) {
      const file = this.files().find((f) => f.replace(/\.jsonl?$/i, "") === d.name);
      const facts = file === undefined ? null : this.read(file);
      if (file === undefined || facts?.entry == null) continue;
      info[d.name] = { file_name: file, ...facts.entry };
    }
    writeWhole(this.dir, INFO_FILE, `${JSON.stringify(info, null, 2)}\n`);
  }

  /**
   * Registers a file already in the folder — one the Agent put there — under `name` (its file
   * name without the extension by default): its format is told from its rows and its entry
   * written with the columns that format needs, as an upload's is. An entry of that name for
   * this file is replaced; a name another file holds is refused.
   */
  register(fileName: string, name?: string): DatasetPreview {
    if (path.basename(fileName) !== fileName || !/\.jsonl?$/i.test(fileName) || fileName === INFO_FILE) throw new DatasetError("bad_name");
    const wanted = name ?? fileName.replace(/\.jsonl?$/i, "");
    if (!NAME.test(wanted)) throw new DatasetError("bad_name");
    const facts = this.read(fileName);
    if (facts === null) throw new DatasetError("no_file");
    if (facts.format === null || facts.entry === null) throw new DatasetError("unknown_format");
    const info = this.info();
    const held = info[wanted];
    if (held !== undefined && held.file_name !== fileName) throw new DatasetError("name_taken");
    info[wanted] = { file_name: fileName, ...facts.entry };
    writeWhole(this.dir, INFO_FILE, `${JSON.stringify(info, null, 2)}\n`);
    return { name: wanted, format: facts.format, rows: facts.rows ?? facts.samples.length, samples: facts.samples };
  }

  preview(name: string): DatasetPreview | null {
    const entry = this.info()[name];
    const file = typeof entry?.file_name === "string" ? entry.file_name : this.files().find((f) => f.replace(/\.jsonl?$/i, "") === name);
    if (file === undefined || path.basename(file) !== file) return null;
    const facts = this.read(file);
    if (facts === null || facts.format === null) return null;
    return { name, format: facts.format, rows: facts.rows ?? facts.samples.length, samples: facts.samples };
  }

  /** Takes an uploaded file: checks it, writes it under a free name, registers it. */
  upload(fileName: string, bytes: Uint8Array): DatasetPreview {
    if (bytes.byteLength > UPLOAD_LIMIT_BYTES) throw new DatasetError("too_large");
    const ext = /\.jsonl$/i.test(fileName) ? ".jsonl" : /\.json$/i.test(fileName) ? ".json" : null;
    if (ext === null) throw new DatasetError("bad_name");
    const rows = parseRows(Buffer.from(bytes).toString("utf8"), ext === ".jsonl");
    if (rows === null) throw new DatasetError("not_json");
    if (rows.length === 0) throw new DatasetError("empty");
    const detected = detectFormat(rows.slice(0, 50));
    if (detected === null) throw new DatasetError("unknown_format");
    const info = this.info();
    const taken = new Set([...Object.keys(info), ...this.files().map((f) => f.replace(/\.jsonl?$/i, ""))]);
    const base =
      path
        .basename(fileName)
        .replace(/\.jsonl?$/i, "")
        .replace(/[^A-Za-z0-9._-]+/g, "_")
        .replace(/^[^A-Za-z0-9]+/, "")
        .slice(0, 56) || "dataset";
    let name = base;
    for (let n = 2; taken.has(name); n++) name = `${base}_${n}`;
    const file = `${name}${ext}`;
    writeWhole(this.dir, file, bytes);
    info[name] = { file_name: file, ...detected.entry };
    writeWhole(this.dir, INFO_FILE, `${JSON.stringify(info, null, 2)}\n`);
    return { name, format: detected.format, rows: rows.length, samples: rows.slice(0, 3).map((r) => sample(detected.format, r)) };
  }
}

function inspect(found: Found, jsonl: boolean): FileFacts {
  const size = found.stat.size;
  const base = { size, mtimeMs: found.stat.mtimeMs };
  const whole = size <= COUNT_CAP ? readRange(found, 0, COUNT_CAP) : null;
  const head = whole ?? readRange(found, 0, HEAD_CAP);
  if (head === null) return { ...base, format: null, rows: null, entry: null, samples: [] };
  const complete = head.buf.length >= head.size;
  const rows = parseRows(head.buf.toString("utf8"), jsonl, complete);
  if (rows === null || rows.length === 0) return { ...base, format: null, rows: null, entry: null, samples: [] };
  const detected = detectFormat(rows.slice(0, 50));
  if (detected === null) return { ...base, format: null, rows: null, entry: null, samples: [] };
  return {
    ...base,
    format: detected.format,
    rows: complete ? rows.length : null,
    entry: detected.entry,
    samples: rows.slice(0, 3).map((r) => sample(detected.format, r)),
  };
}
