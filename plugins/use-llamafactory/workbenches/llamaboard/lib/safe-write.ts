/**
 * The handler's few writes, under the same rules as its reads (./safe-fs.ts): only below a root
 * that is a real directory, never through a link, never onto a file with a second hard link.
 *
 * The Agent's commands may write the same folders, so each write checks the path at the moment
 * it writes: a new file is created exclusively under a temporary name and renamed into place (a
 * rename replaces a link instead of following it), and an append opens without following a link
 * and refuses anything that is not the one regular file it expected.
 */
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { inside, isRealDir } from "./safe-fs.js";

const APPEND_FLAGS =
  fs.constants.O_WRONLY | fs.constants.O_APPEND | fs.constants.O_CREAT | (fs.constants.O_NOFOLLOW ?? 0) | (fs.constants.O_NONBLOCK ?? 0);
const CREATE_FLAGS = fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL | (fs.constants.O_NOFOLLOW ?? 0);

export class UnsafePath extends Error {}

function lstatOrNull(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch {
    return null;
  }
}

/** `root/name`, refused unless root is a real directory and name one plain segment. */
function child(root: string, name: string): string {
  if (!isRealDir(root)) throw new UnsafePath(`${root} is missing or is a link`);
  if (name === "" || name === "." || name === ".." || /[/\\\0]/.test(name)) throw new UnsafePath(`"${name}" is not a file name`);
  const full = path.join(root, name);
  if (!inside(root, full)) throw new UnsafePath(`"${name}" leaves ${root}`);
  return full;
}

/** Makes the folder `root/name`; false when something is already there. */
export function makeDir(root: string, name: string): boolean {
  const dir = child(root, name);
  try {
    fs.mkdirSync(dir);
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "EEXIST") return false;
    throw error;
  }
}

/** Ensures `dir` is a real directory, making it (and its parents) when missing. */
export function ensureDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
  if (!isRealDir(dir)) throw new UnsafePath(`${dir} is a link, not a folder`);
}

/** Writes `root/name` whole: a new file under a temporary name, then renamed over the old one. */
export function writeWhole(root: string, name: string, data: string | Uint8Array): void {
  const target = child(root, name);
  const existing = lstatOrNull(target);
  if (existing !== null && !existing.isFile() && !existing.isSymbolicLink()) throw new UnsafePath(`${name} is not a file`);
  const temp = child(root, `.${name}.${randomBytes(6).toString("hex")}.tmp`);
  const fd = fs.openSync(temp, CREATE_FLAGS, 0o644);
  try {
    fs.writeSync(fd, typeof data === "string" ? Buffer.from(data, "utf8") : data);
  } finally {
    fs.closeSync(fd);
  }
  try {
    fs.renameSync(temp, target);
  } catch (error) {
    fs.rmSync(temp, { force: true });
    throw error;
  }
}

/** Appends `text` to `root/name`, creating it; refuses a link, a hard-linked file or anything not a regular file. */
export function appendText(root: string, name: string, text: string): void {
  const target = child(root, name);
  const fd = fs.openSync(target, APPEND_FLAGS, 0o644);
  try {
    const stat = fs.fstatSync(fd);
    if (!stat.isFile() || stat.nlink !== 1) throw new UnsafePath(`${name} is not a plain file`);
    fs.writeSync(fd, Buffer.from(text, "utf8"));
  } finally {
    fs.closeSync(fd);
  }
}

/** Removes the folder `root/name` and everything in it; links inside are removed, never followed. */
export function removeDir(root: string, name: string): void {
  const dir = child(root, name);
  const stat = lstatOrNull(dir);
  if (stat === null) return;
  if (!stat.isDirectory()) throw new UnsafePath(`${name} is not a folder`);
  fs.rmSync(dir, { recursive: true, force: false, maxRetries: 2 });
}
