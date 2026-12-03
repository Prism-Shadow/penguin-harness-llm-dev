/**
 * The Hugging Face Trainer's `trainer_state.json`: its `log_history` is the only file that records
 * the gradient norm (LlamaFactory's trainer log does not), and the record a run without a
 * trainer log (a plain transformers run) still leaves.
 *
 * It is written into each `checkpoint-<step>/` when the Trainer saves one, and into the run's
 * folder when training ends, so while a run trains the newest checkpoint's copy is the freshest.
 * Parsed copies are cached by file, size and mtime: the file can be megabytes, and a page asks
 * for it every few seconds.
 */
import { childDirs, readJson, realDir, regularFile } from "./safe-fs.js";

/** The largest trainer_state.json the handler parses. */
export const TRAINER_STATE_CAP = 32 * 1024 * 1024;

export interface StateEntry {
  step: number;
  epoch: number | null;
  loss: number | null;
  evalLoss: number | null;
  lr: number | null;
  gradNorm: number | null;
}

export interface TrainerState {
  globalStep: number | null;
  maxSteps: number | null;
  history: StateEntry[];
  /** Which copy this is: `trainer_state.json` or `checkpoint-<n>/trainer_state.json`. */
  file: string;
}

const num = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);

export function parseTrainerState(raw: unknown, file: string): TrainerState | null {
  if (typeof raw !== "object" || raw === null) return null;
  const r = raw as Record<string, unknown>;
  const history: StateEntry[] = [];
  if (Array.isArray(r.log_history)) {
    for (const item of r.log_history) {
      if (typeof item !== "object" || item === null) continue;
      const e = item as Record<string, unknown>;
      const step = num(e.step);
      if (step === null) continue;
      history.push({
        step,
        epoch: num(e.epoch),
        loss: num(e.loss),
        evalLoss: num(e.eval_loss),
        lr: num(e.learning_rate),
        gradNorm: num(e.grad_norm),
      });
    }
  }
  return { globalStep: num(r.global_step), maxSteps: num(r.max_steps), history, file };
}

const CHECKPOINT = /^checkpoint-(\d+)$/;

export class TrainerStateCache {
  private readonly byFile = new Map<string, { size: number; mtimeMs: number; state: TrainerState | null }>();

  /** The freshest trainer state of a run: its own copy or its newest checkpoint's, whichever is further along. */
  read(root: string, run: string): TrainerState | null {
    const candidates: string[][] = [["trainer_state.json"]];
    const dir = realDir(root, run);
    if (dir !== null) {
      const steps = childDirs(dir.dir, 10_000)
        .map((name) => CHECKPOINT.exec(name))
        .filter((m): m is RegExpExecArray => m !== null)
        .sort((a, b) => Number(b[1]) - Number(a[1]));
      if (steps[0]) candidates.push([steps[0][0], "trainer_state.json"]);
    }
    let best: TrainerState | null = null;
    for (const parts of candidates) {
      const state = this.load(root, run, parts);
      if (state !== null && (best === null || (state.globalStep ?? 0) > (best.globalStep ?? 0))) best = state;
    }
    return best;
  }

  private load(root: string, run: string, parts: string[]): TrainerState | null {
    const found = regularFile(root, run, ...parts);
    const key = `${root}\0${run}\0${parts.join("/")}`;
    if (found === null) {
      this.byFile.delete(key);
      return null;
    }
    const cached = this.byFile.get(key);
    if (cached && cached.size === found.stat.size && cached.mtimeMs === found.stat.mtimeMs) return cached.state;
    const state = parseTrainerState(readJson(found.file, TRAINER_STATE_CAP), parts.join("/"));
    this.byFile.set(key, { size: found.stat.size, mtimeMs: found.stat.mtimeMs, state });
    if (this.byFile.size > 512) this.byFile.delete(this.byFile.keys().next().value as string);
    return state;
  }
}
