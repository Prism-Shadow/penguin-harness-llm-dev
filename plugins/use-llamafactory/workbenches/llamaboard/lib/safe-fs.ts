/**
 * How the handler reads the disk: below a root it owns, never through a link, and never more than
 * a cap. Its few writes follow the same rules (./safe-write.ts).
 *
 * The Agent's commands write these folders, so a path there is never trusted: every component
 * from the root down is `lstat`ed and a link anywhere refuses the path, and a path that would
 * leave the root is refused before anything is read. A file is then opened without following a
 * link (O_NOFOLLOW) and without blocking (O_NONBLOCK: a FIFO put in its place cannot hang the
 * server), and the open descriptor must be the very file the walk found — same device and inode,
 * so a folder swapped for a link meanwhile is caught — with no second hard link, which could
 * name a file from outside the root.
 */
import fs from "node:fs";
import path from "node:path";

/** A run directory's name: one path segment, no dot-dot, nothing a shell or a URL mangles. */
export const RUN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

const OPEN_FLAGS = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0) | (fs.constants.O_NONBLOCK ?? 0);

function lstatOrNull(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch {
    return null;
  }
}

/** Whether `child` lies strictly inside `root`. */
export function inside(root: string, child: string): boolean {
  const rel = path.relative(root, child);
  return rel !== "" && !rel.startsWith("..") && !path.isAbsolute(rel);
}

/** Whether `root` is a real directory (not a link to one). */
export function isRealDir(root: string): boolean {
  return lstatOrNull(root)?.isDirectory() ?? false;
}

/**
 * Walks `parts` down from `root`, refusing a link at any step; answers the final path and its
 * stats, or null when it is missing, a link, or leaves the root.
 */
function walk(root: string, parts: readonly string[]): { file: string; stat: fs.Stats } | null {
  if (!isRealDir(root)) return null;
  let current = root;
  let stat: fs.Stats | null = null;
  for (const part of parts) {
    if (part === "" || part === "." || part === ".." || part.includes("/") || part.includes("\\")) return null;
    const next = path.join(current, part);
    if (!inside(root, next)) return null;
    stat = lstatOrNull(next);
    if (stat === null || stat.isSymbolicLink()) return null;
    current = next;
  }
  return stat === null ? null : { file: current, stat };
}

/** A regular file found below the root by `regularFile`, with what `lstat` said of it then. */
export interface Found {
  file: string;
  stat: fs.Stats;
}

/** The regular file at `root/...parts`, or null (missing, a link, a hard-linked file, a directory, outside). */
export function regularFile(root: string, ...parts: string[]): Found | null {
  const found = walk(root, parts);
  return found !== null && found.stat.isFile() && found.stat.nlink === 1 ? found : null;
}

/** The real directory at `root/...parts`, or null. */
export function realDir(root: string, ...parts: string[]): { dir: string; stat: fs.Stats } | null {
  const found = walk(root, parts);
  return found !== null && found.stat.isDirectory() ? { dir: found.file, stat: found.stat } : null;
}

/** The names of the real directories directly under `dir` (links left out), at most `limit`. */
export function childDirs(dir: string, limit: number): string[] {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  return entries
    .filter((entry) => entry.isDirectory() && !entry.isSymbolicLink())
    .map((entry) => entry.name)
    .slice(0, limit);
}

/** Opens a file `regularFile` found, refusing anything that is no longer that very file. */
function openChecked(found: Found): number | null {
  let fd: number;
  try {
    fd = fs.openSync(found.file, OPEN_FLAGS);
  } catch {
    return null;
  }
  const now = fs.fstatSync(fd);
  if (!now.isFile() || now.nlink !== 1 || now.dev !== found.stat.dev || now.ino !== found.stat.ino) {
    fs.closeSync(fd);
    return null;
  }
  return fd;
}

export interface Bytes {
  buf: Buffer;
  /** The file's size when it was read. */
  size: number;
}

/** Bytes [start, end) of `file`, at most `cap` of them. */
export function readRange(file: Found, start: number, cap: number): Bytes | null {
  const fd = openChecked(file);
  if (fd === null) return null;
  try {
    const size = fs.fstatSync(fd).size;
    const from = Math.max(0, Math.min(start, size));
    const length = Math.min(cap, size - from);
    const buf = Buffer.alloc(Math.max(0, length));
    let read = 0;
    while (read < length) {
      const n = fs.readSync(fd, buf, read, length - read, from + read);
      if (n === 0) break;
      read += n;
    }
    return { buf: buf.subarray(0, read), size };
  } finally {
    fs.closeSync(fd);
  }
}

export interface Text {
  text: string;
  size: number;
  truncated: boolean;
}

/** A whole text file up to `cap` bytes; a longer one is cut at the cap. */
export function readText(file: Found, cap: number): Text | null {
  const got = readRange(file, 0, cap);
  if (got === null) return null;
  return { text: got.buf.toString("utf8"), size: got.size, truncated: got.size > got.buf.length };
}

/** A JSON file up to `cap` bytes, or null when it is missing, too large or does not parse. */
export function readJson(file: Found, cap: number): unknown {
  const got = readText(file, cap);
  if (got === null || got.truncated) return null;
  try {
    return JSON.parse(got.text) as unknown;
  } catch {
    return null;
  }
}

/** The last `cap` bytes of a text file, starting at a line boundary when the file is longer. */
export function readTail(file: Found, cap: number): Text | null {
  const fd = openChecked(file);
  if (fd === null) return null;
  let size: number;
  try {
    size = fs.fstatSync(fd).size;
  } finally {
    fs.closeSync(fd);
  }
  const start = Math.max(0, size - cap);
  const got = readRange(file, start, cap);
  if (got === null) return null;
  let buf = got.buf;
  if (start > 0) {
    const nl = buf.indexOf(10);
    buf = nl >= 0 ? buf.subarray(nl + 1) : buf;
  }
  return { text: buf.toString("utf8"), size: got.size, truncated: start > 0 };
}

/** The complete lines in the first `cap` bytes of a file (a cut-off last line is dropped). */
export function readHeadLines(file: Found, cap: number): { lines: string[]; size: number; complete: boolean } | null {
  const got = readRange(file, 0, cap);
  if (got === null) return null;
  const complete = got.size <= got.buf.length;
  let buf = got.buf;
  if (!complete) {
    const end = buf.lastIndexOf(10);
    buf = end >= 0 ? buf.subarray(0, end) : Buffer.alloc(0);
  }
  return { lines: buf.toString("utf8").split("\n"), size: got.size, complete };
}
