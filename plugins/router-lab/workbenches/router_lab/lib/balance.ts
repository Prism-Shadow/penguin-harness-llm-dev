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

/** A dataset_info key that names a balanced copy rather than a split of its own. */
export const isBalancedName = (key: string) => /_oversample_r\d+$/.test(key);

export interface BalancedDataset {
  /** The dataset name the train YAML uses. */
  dataset: string;
  /** Its file in the run's `llamafactory/`. */
  file: string;
  ratio: number;
  rowsBefore: number;
  rowsAfter: number;
  target: number;
  byLabel: LabelCount[];
}

/**
 * The balanced copy of the run's training split. With `write`, its file and its dataset_info
 * entry are written into the run (the entry beside the splits', which stay as they are); without,
 * only what it would hold is computed, for a preview.
 */
export function balancedDataset(runDir: string, info: DatasetInfo, names: DatasetNames, ratio: number, write: boolean): BalancedDataset {
  const dir = path.join(runDir, "llamafactory");
  const entry = info[names.train] ?? {};
  const trainFile = entry.file_name ?? `${names.train}.json`;
  const rows = readJson<Row[]>(path.join(dir, trainFile));
  if (!Array.isArray(rows) || rows.length === 0)
    throw conflict("missing_dataset", `The run's training split ${trainFile} could not be read`, "Label the run again.");
  const result = oversample(rows, ratio);
  const dataset = balancedName(names.train, ratio);
  const file = `${dataset}.json`;
  if (write) {
    writeFileAtomic(path.join(dir, file), `${JSON.stringify(result.rows, null, 2)}\n`);
    const next: DatasetInfo = { ...info, [dataset]: { ...entry, file_name: file } };
    writeFileAtomic(path.join(dir, "dataset_info.json"), `${JSON.stringify(next, null, 2)}\n`);
  }
  return { dataset, file, ratio, rowsBefore: rows.length, rowsAfter: result.rows.length, target: result.target, byLabel: result.byLabel };
}

/** The lines heading a balanced run's train YAML: what changed in the dataset, label by label. */
export function balanceComment(b: BalancedDataset, train: string): string {
  const width = Math.max(...b.byLabel.map((l) => l.label.length), 5);
  const lines = [
    `# dataset: ${b.dataset} = ${train} with rare labels repeated (oversample, ratio ${b.ratio.toFixed(2)}, target ${b.target} rows per label)`,
    `#   ${"label".padEnd(width)}  rows  repeated`,
    ...b.byLabel.map((l) => `#   ${l.label.padEnd(width)}  ${String(l.rows).padStart(4)}  ${`+${l.repeated}`.padStart(8)}`),
    `#   ${b.rowsBefore} -> ${b.rowsAfter} rows; validation and test unchanged`,
  ];
  return `${lines.join("\n")}\n`;
}
