/**
 * Rare-label oversampling for a training run. Most questions carry one label (0.00: the cheap
 * tier always right), and a router trained on them as they are can learn to answer that label
 * for everything. A balanced run trains on a copy of the run's training split in which every
 * label rarer than the most common one is repeated up to a target count; no row is dropped, and
 * the validation and test splits are never read or written here, so every number is still
 * measured on the data as it is.
 *
 * The copy sits beside the training split in the run's `llamafactory/` with its own
 * `dataset_info.json` entry, named after the split and the ratio (`router_train_oversample_r100`),
 * and is rebuilt from the current training split every time a balanced run starts.
 */
import path from "node:path";
import { conflict } from "./errors.js";
import { readJson, writeFileAtomic } from "./files.js";
import type { DatasetNames } from "./recipes.js";
import type { TargetSpec } from "./targets.js";
import { mapAnswer, targetTag } from "./targets.js";

export type Balance = "none" | "oversample";

interface Row {
  output?: unknown;
  [key: string]: unknown;
}

type DatasetInfo = Record<string, { file_name?: string; [key: string]: unknown }>;

export interface LabelCount {
  label: string;
  /** Rows with this label in the training split. */
  rows: number;
  /** Copies added to reach the target. */
  repeated: number;
}

export interface Oversampled {
  rows: Row[];
  /** Each label's rows and added copies, labels in ascending order. */
  byLabel: LabelCount[];
  /** The count every label is brought up to: ⌈ratio × the most common label's count⌉. */
  target: number;
}

/**
 * The rows, then for each label below the target its rows again in order, cycling, until the
 * label reaches ⌈ratio × the most common label's count⌉. `ratio` 1 balances every label fully;
 * a smaller ratio lifts the rare ones part of the way. Labels at or above the target are as they
 * were.
 */
export function oversample(rows: readonly Row[], ratio: number): Oversampled {
  const groups = new Map<string, Row[]>();
  for (const row of rows) {
    const label = String(row.output ?? "");
    const group = groups.get(label);
    if (group) group.push(row);
    else groups.set(label, [row]);
  }
  const most = Math.max(0, ...[...groups.values()].map((g) => g.length));
  // A hair under the product before rounding up, so 0.5 × 55 is 28 and 1 × 55 stays 55.
  const target = most === 0 ? 0 : Math.ceil(ratio * most - 1e-9);
  const out = [...rows];
  const byLabel: LabelCount[] = [];
  for (const label of [...groups.keys()].sort()) {
    const group = groups.get(label)!;
    const repeated = Math.max(0, target - group.length);
    for (let i = 0; i < repeated; i++) out.push(group[i % group.length]!);
    byLabel.push({ label, rows: group.length, repeated });
  }
  return { rows: out, byLabel, target };
}

/** The dataset name of a balanced copy: the split's name, the method and the ratio in percent. */
export const balancedName = (train: string, ratio: number) => `${train}_oversample_r${Math.round(ratio * 100)}`;

/** The dataset name of a derived copy: the split's, then the target's tag, then the oversampling. */
export const derivedName = (split: string, target: TargetSpec, ratio: number | null) => {
  const tag = targetTag(target);
  const base = tag ? `${split}_${tag}` : split;
  return ratio === null ? base : balancedName(base, ratio);
};

/** A dataset_info key that names a derived copy (another target, rare labels repeated) rather than a split of its own. */
export const isBalancedName = (key: string) => /(_count|_binary[12]|_oversample_r\d+)$/.test(key);

export interface BalancedDataset {
  /** The dataset name the train YAML uses. */
  dataset: string;
  /** Its file in the run's `llamafactory/`. */
  file: string;
  /** The oversampling ratio, or null when only the answers were rewritten. */
  ratio: number | null;
  rowsBefore: number;
  rowsAfter: number;
  target: number;
  byLabel: LabelCount[];
  /** The validation copy with its answers rewritten for the target, when the target is not the strings. */
  val: { dataset: string; file: string } | null;
}

/**
 * The derived copies a run trains on: the training split with its answers rewritten for the
 * target and, when `ratio` is set, its rare labels repeated; and, for another target than the
 * strings, the validation split with its answers rewritten (for the validation loss). With
 * `write`, the files and their dataset_info entries are written into the run, beside the splits',
 * which stay as they are; without, only what they would hold is computed, for a preview.
 */
export function trainingDataset(
  runDir: string,
  info: DatasetInfo,
  names: DatasetNames,
  opts: { ratio: number | null; target: TargetSpec },
  write: boolean,
): BalancedDataset {
  const dir = path.join(runDir, "llamafactory");
  const read = (split: string) => {
    const entry = info[split] ?? {};
    const file = entry.file_name ?? `${split}.json`;
    const rows = readJson<Row[]>(path.join(dir, file));
    if (!Array.isArray(rows) || rows.length === 0)
      throw conflict("missing_dataset", `The run's split ${file} could not be read`, "Label the run again.");
    return { entry, rows: rows.map((row) => ({ ...row, output: mapAnswer(row.output, opts.target) })) };
  };
  const train = read(names.train);
  const result = opts.ratio === null ? { rows: train.rows, target: 0, byLabel: [] as LabelCount[] } : oversample(train.rows, opts.ratio);
  const dataset = derivedName(names.train, opts.target, opts.ratio);
  const file = `${dataset}.json`;
  const val = opts.target.target !== "strings" && names.val !== null ? { split: names.val, dataset: derivedName(names.val, opts.target, null) } : null;
  if (write) {
    const next: DatasetInfo = { ...info, [dataset]: { ...train.entry, file_name: file } };
    writeFileAtomic(path.join(dir, file), `${JSON.stringify(result.rows, null, 2)}\n`);
    if (val) {
      const v = read(val.split);
      writeFileAtomic(path.join(dir, `${val.dataset}.json`), `${JSON.stringify(v.rows, null, 2)}\n`);
      next[val.dataset] = { ...v.entry, file_name: `${val.dataset}.json` };
    }
    writeFileAtomic(path.join(dir, "dataset_info.json"), `${JSON.stringify(next, null, 2)}\n`);
  }
  return {
    dataset,
    file,
    ratio: opts.ratio,
    rowsBefore: train.rows.length,
    rowsAfter: result.rows.length,
    target: result.target,
    byLabel: result.byLabel,
    val: val ? { dataset: val.dataset, file: `${val.dataset}.json` } : null,
  };
}

/** The balanced copy of the run's training split, the answers as they are (see trainingDataset). */
export function balancedDataset(runDir: string, info: DatasetInfo, names: DatasetNames, ratio: number, write: boolean): BalancedDataset {
  return trainingDataset(runDir, info, names, { ratio, target: { target: "strings", binaryCut: 1 } }, write);
}

/** The lines heading a balanced run's train YAML: what changed in the dataset, label by label. */
export function balanceComment(b: BalancedDataset, train: string): string {
  if (b.ratio === null) return `# dataset: ${b.dataset} = ${train} with its answers rewritten${b.val ? `; validation: ${b.val.dataset}` : ""}\n`;
  const width = Math.max(...b.byLabel.map((l) => l.label.length), 5);
  const lines = [
    `# dataset: ${b.dataset} = ${train} with rare labels repeated (oversample, ratio ${b.ratio.toFixed(2)}, target ${b.target} rows per label)`,
    `#   ${"label".padEnd(width)}  rows  repeated`,
    ...b.byLabel.map((l) => `#   ${l.label.padEnd(width)}  ${String(l.rows).padStart(4)}  ${`+${l.repeated}`.padStart(8)}`),
    `#   ${b.rowsBefore} -> ${b.rowsAfter} rows; ${b.val ? `validation answers rewritten as ${b.val.dataset}, test unchanged` : "validation and test unchanged"}`,
  ];
  return `${lines.join("\n")}\n`;
}
