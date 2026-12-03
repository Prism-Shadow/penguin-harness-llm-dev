/**
 * LlamaFactory's `trainer_log.jsonl`, read as it grows.
 *
 * LlamaFactory's LogCallback appends one JSON object per logging step while it trains:
 * `{"current_steps", "total_steps", "loss", "lr", "epoch", "percentage", "elapsed_time",
 * "remaining_time"}`, with `eval_loss` on an evaluation's line and a closing line without a
 * loss. A page polls every few seconds, so the file is read incrementally: each read parses only
 * the bytes appended since the last one, up to the last complete line (a line still being written
 * waits for the next read). A file that shrank or was replaced (`overwrite_output_dir` deletes it
 * when a new run starts in the same folder) is read again from the start. A file longer than the
 * cap is read from its newest bytes.
 */
import { readRange, regularFile } from "./safe-fs.js";
import type { Found } from "./safe-fs.js";

/** The most of a trainer log the handler reads: its newest 64 MiB (about 250,000 steps). */
export const TRAINER_LOG_CAP = 64 * 1024 * 1024;
/** The most rows kept per run; older ones are dropped first. */
export const TRAINER_LOG_MAX_ROWS = 200_000;

export interface LogRow {
  step: number;
  totalSteps: number | null;
  loss: number | null;
  evalLoss: number | null;
  lr: number | null;
  epoch: number | null;
  percentage: number | null;
  elapsed: string | null;
  remaining: string | null;
}

export interface TrainerLog {
  rows: LogRow[];
  truncated: boolean;
  /** The file's mtime in ms, or null when there is no trainer log. */
  mtimeMs: number | null;
}

interface Cached {
  dev: number;
  ino: number;
  /** When the file was created, where the platform says (0 where it does not). */
  birthtimeMs: number;
  /** Where the next read starts: just past the last complete line parsed. */
  cursor: number;
  size: number;
  mtimeMs: number;
  rows: LogRow[];
  truncated: boolean;
}

const num = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);
const str = (value: unknown): string | null => (typeof value === "string" && value !== "" ? value : null);

/** One line of the log, or null when it is not one (blank, cut off, not JSON, no step). */
export function parseRow(line: string): LogRow | null {
  const text = line.trim();
  if (text === "") return null;
  let row: unknown;
  try {
    row = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof row !== "object" || row === null) return null;
  const r = row as Record<string, unknown>;
  const step = num(r.current_steps);
  if (step === null) return null;
  return {
    step,
    totalSteps: num(r.total_steps),
    loss: num(r.loss),
    evalLoss: num(r.eval_loss),
    lr: num(r.lr),
    epoch: num(r.epoch),
    percentage: num(r.percentage),
    elapsed: str(r.elapsed_time),
    remaining: str(r.remaining_time),
  };
}

/** The most runs whose parsed logs are kept between polls: more than the Runs table lists (runs.ts MAX_RUNS). */
const MAX_CACHED = 600;

export class TrainerLogCache {
  private readonly byFile = new Map<string, Cached>();

  constructor(
    private readonly cap = TRAINER_LOG_CAP,
    private readonly maxRows = TRAINER_LOG_MAX_ROWS,
  ) {}

  /** The rows of `<runDir>/trainer_log.jsonl`, `runDir` being a run found under `root`. */
  read(root: string, run: string): TrainerLog {
    const found = regularFile(root, run, "trainer_log.jsonl");
    const key = `${root}\0${run}`;
    if (found === null) {
      this.byFile.delete(key);
      return { rows: [], truncated: false, mtimeMs: null };
    }
    const { stat } = found;
    let cached = this.byFile.get(key);
    // A new file may reuse the old one's inode: its creation time (where known) or a size below
    // what was already read tells it apart.
    const replaced =
      cached !== undefined &&
      (cached.dev !== stat.dev ||
        cached.ino !== stat.ino ||
        stat.size < Math.abs(cached.cursor) ||
        (cached.birthtimeMs > 0 && stat.birthtimeMs > 0 && cached.birthtimeMs !== stat.birthtimeMs));
    if (cached === undefined || replaced) {
      const start = stat.size > this.cap ? stat.size - this.cap : 0;
      cached = { dev: stat.dev, ino: stat.ino, birthtimeMs: stat.birthtimeMs, cursor: start, size: -1, mtimeMs: -1, rows: [], truncated: start > 0 };
      // A read from the middle starts at the next line.
      if (start > 0) cached.cursor = -start;
    }
    if (cached.size !== stat.size || cached.mtimeMs !== stat.mtimeMs) this.advance(found, cached);
    cached.size = stat.size;
    cached.mtimeMs = stat.mtimeMs;
    this.byFile.delete(key);
    this.byFile.set(key, cached);
    if (this.byFile.size > MAX_CACHED) this.byFile.delete(this.byFile.keys().next().value as string);
    return { rows: cached.rows, truncated: cached.truncated, mtimeMs: stat.mtimeMs };
  }

  /** Parses what was appended since `cached.cursor`; a negative cursor means "skip to the next line first". */
  private advance(file: Found, cached: Cached): void {
    const skipFirst = cached.cursor < 0;
    const start = Math.abs(cached.cursor);
    const got = readRange(file, start, this.cap);
    if (got === null) return;
    let buf = got.buf;
    let offset = start;
    if (skipFirst) {
      const nl = buf.indexOf(10);
      if (nl < 0) return;
      buf = buf.subarray(nl + 1);
      offset += nl + 1;
    }
    const end = buf.lastIndexOf(10);
    if (end < 0) {
      cached.cursor = skipFirst ? -start : start;
      return;
    }
    for (const line of buf.subarray(0, end).toString("utf8").split("\n")) {
      const row = parseRow(line);
      if (row !== null) cached.rows.push(row);
    }
    cached.cursor = offset + end + 1;
    const overflow = cached.rows.length - this.maxRows;
    if (overflow > 0) {
      cached.rows.splice(0, overflow);
      cached.truncated = true;
    }
  }
}
