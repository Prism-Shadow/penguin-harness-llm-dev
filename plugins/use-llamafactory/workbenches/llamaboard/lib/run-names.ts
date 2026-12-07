/**
 * Run names. A run is one folder under the runs root and is never overwritten, so a retrained
 * run takes the next free name: `qwen-lora` → `qwen-lora-2` → `qwen-lora-3`, and `qwen-lora-2`
 * retrained becomes `qwen-lora-3`, not `qwen-lora-2-2`.
 */
import { RUN_NAME } from "./safe-fs.js";

export { RUN_NAME };

const SUFFIX = /^(.*?)-(\d{1,4})$/;

export function nextName(name: string, taken: ReadonlySet<string>): string {
  const m = SUFFIX.exec(name);
  const base = m && m[1] !== "" ? m[1]! : name;
  for (let n = m ? Number(m[2]) + 1 : 2; n < 10_000; n++) {
    const candidate = `${base.slice(0, 120)}-${n}`;
    if (!taken.has(candidate)) return candidate;
  }
  return `${base.slice(0, 100)}-${Date.now().toString(36)}`;
}

/** A name for a new run from its model and method: `qwen3.5-0.8b-lora`. */
export function suggestName(model: string | null, method: string | null, taken: ReadonlySet<string>): string {
  const tail = (model ?? "run").split("/").pop() ?? "run";
  const raw = `${tail}-${method ?? "sft"}`.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "");
  const base = RUN_NAME.test(raw) ? raw.slice(0, 100) : "run";
  return taken.has(base) ? nextName(base, taken) : base;
}
