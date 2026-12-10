/**
 * The config keys a diagnosis changed: those the fix the Agent drafted sets to a value the failed
 * run's config did not have (a new key included), both read as flat YAML; a key the fix drops has
 * nothing left to keep. Numbers compare by value (`1e-4` is `1.0e-4`); the folders the
 * workbench sets itself (`output_dir`, `dataset_dir`) are left out. The fix's checklist keeps these when another row changes — and only these: a
 * diagnosis answers no request of the user's, so nothing else is the user's choice to protect.
 */
import { readFlatYaml } from "./config-yaml.js";

const PLACED = new Set(["output_dir", "dataset_dir"]);

const same = (a: string | undefined, b: string): boolean => {
  if (a === undefined) return false;
  const [x, y] = [Number(a), Number(b)];
  return a.trim() !== "" && b.trim() !== "" && Number.isFinite(x) && Number.isFinite(y) ? x === y : a === b;
};

export function changedKeys(ran: string, fix: string): string[] {
  const [before, after] = [readFlatYaml(ran), readFlatYaml(fix)];
  return Object.keys(after)
    .filter((k) => !PLACED.has(k) && !same(before[k], after[k]))
    .sort();
}
