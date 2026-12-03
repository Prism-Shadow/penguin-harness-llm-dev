/**
 * The router's scores on a split, binned per label: for each label (the share of the cheap
 * tier's three answers that were wrong), how many questions scored in each tenth of [0, 1]. A
 * router that has learned puts the 0.00 questions low and the 1.00 questions high.
 */
import path from "node:path";
import { readJsonl } from "./files.js";
import { LABELS } from "./recipes.js";

export interface LabelHistogram {
  label: string;
  n: number;
  /** Questions per bin, the first bin [0, 0.1), the last [0.9, 1]. */
  counts: number[];
}

export interface ScoreHistogram {
  bins: number;
  labels: LabelHistogram[];
}

/** Scores binned by label; a label outside the four is left out. */
export function scoreHistogram(rows: readonly { score: number; label: string }[], bins = 10): ScoreHistogram {
  const byLabel = new Map<string, number[]>(LABELS.map((l) => [l, new Array<number>(bins).fill(0)]));
  for (const { score, label } of rows) {
    const counts = byLabel.get(label);
    if (!counts || !Number.isFinite(score)) continue;
    counts[Math.min(bins - 1, Math.max(0, Math.floor(score * bins)))]!++;
  }
  return { bins, labels: LABELS.map((label) => ({ label, n: byLabel.get(label)!.reduce((a, b) => a + b, 0), counts: byLabel.get(label)! })) };
}

/**
 * The predictions a metrics file was evaluated from: its name less the split and threshold
 * suffixes (`full-1.gen.t0.40.val` → `full-1.gen`).
 */
export const predictionsOf = (metricsName: string) => metricsName.replace(/\.val$/, "").replace(/\.(t\d\.\d\d|d\d+\.\d)$/, "");

/** The histogram of one split of a run's predictions, the labels from `labeled.jsonl`; null without predictions. */
export function predictionHistogram(runDir: string, predictions: string, split: "val" | "test"): ScoreHistogram | null {
  const rows = readJsonl<{ id?: string; score?: number; split?: string }>(path.join(runDir, "predictions", `${predictions}.jsonl`));
  if (rows.length === 0) return null;
  const labels = new Map<string, string>();
  for (const row of readJsonl<{ id?: string; difficulty?: number }>(path.join(runDir, "labeled.jsonl")))
    if (typeof row.id === "string" && typeof row.difficulty === "number") labels.set(row.id, row.difficulty.toFixed(2));
  const scored: { score: number; label: string }[] = [];
  for (const row of rows) {
    if (row.split !== split || typeof row.id !== "string" || typeof row.score !== "number") continue;
    const label = labels.get(row.id);
    if (label !== undefined) scored.push({ score: row.score, label });
  }
  return scoreHistogram(scored);
}
