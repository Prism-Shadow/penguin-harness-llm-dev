/**
 * One fake per boundary: a runs root on a temp folder, filled with the files LlamaFactory writes,
 * and the handler's API over it with a clock the test sets.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach } from "vitest";
import { createApi } from "../workbenches/llamaboard/lib/routes.js";

const made: string[] = [];
afterEach(() => {
  for (const dir of made.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

export function tempDir(prefix = "lf-"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  made.push(dir);
  return dir;
}

/** A trainer_log.jsonl line as LlamaFactory's LogCallback writes it. */
export function logLine(step: number, total: number, fields: { loss?: number; eval_loss?: number; lr?: number; epoch?: number } = {}): string {
  return JSON.stringify({
    current_steps: step,
    total_steps: total,
    ...fields,
    percentage: Math.round((step / total) * 10000) / 100,
    elapsed_time: "0:00:10",
    remaining_time: "0:01:30",
  });
}

export const NOW = Date.parse("2026-12-03T12:00:00Z");

export class RunsRoot {
  readonly root: string;
  private clock = NOW;
  readonly api: ReturnType<typeof createApi>;

  constructor() {
    this.root = path.join(tempDir(), "runs");
    fs.mkdirSync(this.root, { recursive: true });
    this.api = createApi(this.root, () => this.clock);
  }

  /** Moves the handler's clock to `ms` after NOW. */
  at(ms: number): this {
    this.clock = NOW + ms;
    return this;
  }

  dir(run: string): string {
    const dir = path.join(this.root, run);
    fs.mkdirSync(dir, { recursive: true });
    return dir;
  }

  /** Writes `<run>/<file>` and stamps it as written `ageMs` before NOW. */
  write(run: string, file: string, content: string, ageMs = 0): string {
    const full = path.join(this.dir(run), file);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    fs.writeFileSync(full, content);
    this.age(run, file, ageMs);
    return full;
  }

  append(run: string, file: string, content: string, ageMs = 0): void {
    fs.appendFileSync(path.join(this.dir(run), file), content);
    this.age(run, file, ageMs);
  }

  age(run: string, file: string, ageMs: number): void {
    const t = new Date(NOW - ageMs);
    fs.utimesSync(path.join(this.root, run, file), t, t);
    fs.utimesSync(path.join(this.root, run), t, t);
  }

  get(route: string, query: Record<string, string> = {}): { status: number; body: any } {
    return this.api.handle({ method: "GET", path: route, query }) as { status: number; body: any };
  }
}
