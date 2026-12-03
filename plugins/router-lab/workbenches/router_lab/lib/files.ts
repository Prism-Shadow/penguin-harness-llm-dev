/**
 * File reads the routes serve: a JSON or JSON-lines file, a slice of a log from a byte cursor,
 * each refusing a link (the Agent's commands can write the data folder, so a path is never
 * followed through a link it may have left). What leaves through a log route is redacted.
 */
import fs from "node:fs";
import path from "node:path";

/** The most a log read answers at once. */
export const LOG_CHUNK_BYTES = 64 * 1024;

/** Whether `file` is a regular file (not a link). */
export function isFile(file: string): boolean {
  try {
    return fs.lstatSync(file).isFile();
  } catch {
    return false;
  }
}

export function isDir(dir: string): boolean {
  try {
    return fs.lstatSync(dir).isDirectory();
  } catch {
    return false;
  }
}

export function readJson<T = unknown>(file: string): T | null {
  if (!isFile(file)) return null;
  try {
    return JSON.parse(fs.readFileSync(file, "utf8")) as T;
  } catch {
    return null;
  }
}

/** The parsed lines of a JSON-lines file; a line that does not parse is skipped. */
export function readJsonl<T = Record<string, unknown>>(file: string): T[] {
  if (!isFile(file)) return [];
  const out: T[] = [];
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    const text = line.trim();
    if (text === "") continue;
    try {
      out.push(JSON.parse(text) as T);
    } catch {
      // a line still being written, or not JSON at all
    }
  }
  return out;
}

export function countLines(file: string): number {
  if (!isFile(file)) return 0;
  let n = 0;
  for (const line of fs.readFileSync(file, "utf8").split("\n")) if (line.trim() !== "") n++;
  return n;
}

export function writeFileAtomic(file: string, data: string, mode?: number): void {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, data, mode === undefined ? undefined : { mode });
  fs.renameSync(tmp, file);
}

/**
 * Strings that look like credentials, replaced before a log leaves the handler: bearer tokens,
 * `sk-` style keys, and `key=`/`token=` assignments. The key is never read here; this is the
 * second line of defence against a tool that prints one.
 */
const SECRET_PATTERNS: readonly RegExp[] = [
  /(authorization:\s*bearer\s+)[^\s"']+/gi,
  /(bearer\s+)[A-Za-z0-9._~+/=-]{16,}/gi,
  /\b(sk-)[A-Za-z0-9_-]{12,}/g,
  /((?:api[_-]?key|token|secret)\s*[=:]\s*["']?)[A-Za-z0-9._~+/=-]{12,}/gi,
];

export function redact(text: string): string {
  let out = text;
  for (const pattern of SECRET_PATTERNS) out = out.replace(pattern, "$1[redacted]");
  return out;
}

export interface LogSlice {
  text: string;
  /** Where the next read starts. */
  cursor: number;
  /** The file's size now. */
  size: number;
}

/**
 * The bytes of `file` from `cursor`, at most LOG_CHUNK_BYTES, cut back to the last full line
 * so a multi-byte character or a JSON line is never split between two reads. A negative cursor
 * reads the last `-cursor` bytes (from a line start), for a page that opens on a long log.
 */
export function readSlice(file: string, cursor: number): LogSlice {
  if (!isFile(file)) return { text: "", cursor: Math.max(cursor, 0), size: 0 };
  const size = fs.statSync(file).size;
  let start = cursor < 0 ? Math.max(0, size + cursor) : Math.min(cursor, size);
  const fd = fs.openSync(file, "r");
  try {
    if (cursor < 0 && start > 0) {
      // Begin after the next newline, so the first line shown is whole.
      const probe = Buffer.alloc(Math.min(4096, size - start));
      fs.readSync(fd, probe, 0, probe.length, start);
      const nl = probe.indexOf(10);
      if (nl >= 0) start += nl + 1;
    }
    const length = Math.min(LOG_CHUNK_BYTES, size - start);
    if (length <= 0) return { text: "", cursor: start, size };
    const buf = Buffer.alloc(length);
    fs.readSync(fd, buf, 0, length, start);
    let end = buf.lastIndexOf(10) + 1;
    // A single line longer than a chunk is answered as it is.
    if (end === 0) end = length;
    return { text: redact(buf.subarray(0, end).toString("utf8")), cursor: start + end, size };
  } finally {
    fs.closeSync(fd);
  }
}

/** The last `lines` lines of a file, for a status summary. */
export function tailLines(file: string, lines: number): string[] {
  const slice = readSlice(file, -16 * 1024);
  return slice.text.split("\n").filter((line) => line !== "").slice(-lines);
}

/** `dir`'s entries that are directories (links refused). */
export function subdirs(dir: string): string[] {
  if (!isDir(dir)) return [];
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
}

/** Copies a directory tree of regular files; links are skipped. */
export function copyTree(from: string, to: string): number {
  let copied = 0;
  fs.mkdirSync(to, { recursive: true });
  for (const entry of fs.readdirSync(from, { withFileTypes: true })) {
    const src = path.join(from, entry.name);
    const dst = path.join(to, entry.name);
    if (entry.isDirectory()) copied += copyTree(src, dst);
    else if (entry.isFile()) {
      fs.copyFileSync(src, dst);
      copied++;
    }
  }
  return copied;
}
