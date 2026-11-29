/**
 * The test operating curve: at each threshold of the evaluation's sweep, the test accuracy and the
 * savings against always the strong tier, with two named points. The validation-tuned threshold is
 * the result. The reference point, the cheapest threshold whose test accuracy reaches always
 * strong's, is chosen on test: it shows what the scores could do, never what the router does.
 */
import type { MetricsSummary } from "./metrics.js";

export interface OperatingPoint {
  threshold: number;
  accuracy: number;
  costCny: number;
  /** Savings against always the strong tier, in percent (0–100). */
  savingsPercent: number;
}

export interface OperatingCurve {
  points: OperatingPoint[];
  /** The threshold tuned on validation (or fixed), at its exact test accuracy and savings. */
  tuned: OperatingPoint | null;
  /** For reference only, chosen on test: the cheapest threshold reaching always-strong accuracy. */
  reference: OperatingPoint | null;
  strongAccuracy: number | null;
}

const savings = (cost: number, strong: number) => (strong > 0 ? (100 * (strong - cost)) / strong : 0);

export function operatingCurve(summary: MetricsSummary): OperatingCurve | null {
  const strong = summary.policies.strong;
  if (summary.split !== "test" || strong?.costCny == null || strong.accuracy == null || summary.sweep.length === 0) return null;
  const strongCost = strong.costCny;
  const points = summary.sweep.map((p) => ({ threshold: p.threshold, accuracy: p.accuracy, costCny: p.costCny, savingsPercent: savings(p.costCny, strongCost) }));
  const routed = summary.policies.routed;
  const tuned =
    summary.threshold !== null && routed?.accuracy != null && routed.costCny != null
      ? { threshold: summary.threshold, accuracy: routed.accuracy, costCny: routed.costCny, savingsPercent: savings(routed.costCny, strongCost) }
      : null;
  // From the highest threshold down (the cheapest first), the first that reaches always strong.
  const reference = [...points].sort((a, b) => b.threshold - a.threshold).find((p) => p.accuracy >= strong.accuracy! - 1e-9) ?? null;
  return { points: [...points].sort((a, b) => a.threshold - b.threshold), tuned, reference, strongAccuracy: strong.accuracy };
}
