/**
 * The gradient norm of every logged step, read from the Trainer's own printout in
 * running_log.txt while the run trains.
 *
 * LlamaFactory's trainer log has no gradient norm, and trainer_state.json records it only at each
 * checkpoint. But the Hugging Face Trainer prints every logging step's metrics to the console as a
 * Python dict of 4-significant-digit strings —
 * `{'loss': '1.201', 'grad_norm': '1.921', 'learning_rate': '8.431e-05', 'epoch': '0.4667'}` — and
 * the Skill's launch command sends that console to running_log.txt. Such a line carries no step,
 * so it is matched to the trainer log's row with the same epoch and loss at that precision.
 */
import { readTail, regularFile } from "./safe-fs.js";

/** How much of the end of running_log.txt is searched. */
const TAIL_CAP = 8 * 1024 * 1024;

/** One `'key': 'value'` pair of the printed dict (values may also be printed bare). */
const PAIR = /'([\w./-]+)': '?([-+\w.]+)'?/g;

/** A value as the Trainer prints it (`f"{v:.4g}"`), as a number, for matching. */
export const at4 = (v: number): number => Number(v.toPrecision(4));

/** `epoch|loss` at 4 significant digits → the gradient norm printed with them. */
export function parseGradNorms(text: string): Map<string, number> {
  const out = new Map<string, number>();
  for (const raw of text.split("\n")) {
    // A progress bar may share the line: the dict is what starts at its last "{'".
    const start = raw.lastIndexOf("{'");
    if (start < 0 || !raw.includes("'grad_norm'")) continue;
    const fields: Record<string, number> = {};
    for (const m of raw.slice(start).matchAll(PAIR)) fields[m[1]!] = Number(m[2]);
    const { loss, grad_norm: gradNorm, epoch } = fields;
    if (loss === undefined || gradNorm === undefined || epoch === undefined) continue;
    if (![loss, gradNorm, epoch].every(Number.isFinite)) continue;
    out.set(`${at4(epoch)}|${at4(loss)}`, gradNorm);
  }
  return out;
}

export class GradNormCache {
  private readonly byRun = new Map<string, { size: number; mtimeMs: number; norms: Map<string, number> }>();

  read(root: string, run: string): Map<string, number> {
    const found = regularFile(root, run, "running_log.txt");
    const key = `${root}\0${run}`;
    if (found === null) {
      this.byRun.delete(key);
      return new Map();
    }
    const cached = this.byRun.get(key);
    if (cached && cached.size === found.stat.size && cached.mtimeMs === found.stat.mtimeMs) return cached.norms;
    const norms = parseGradNorms(readTail(found.file, TAIL_CAP)?.text ?? "");
    this.byRun.set(key, { size: found.stat.size, mtimeMs: found.stat.mtimeMs, norms });
    if (this.byRun.size > 256) this.byRun.delete(this.byRun.keys().next().value as string);
    return norms;
  }
}
