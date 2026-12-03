/**
 * The metrics summary the handler answers (`GET /runs/<run>/metrics/<name>` → `summary`, see
 * ../lib/metrics.ts): the tiers' words, one name per number. Accuracies and shares are fractions;
 * `savingsPercent` is a percent.
 */
export type PolicyName = "cheap" | "strong" | "routed" | "oracle" | "random";

export const POLICIES: readonly PolicyName[] = ["cheap", "strong", "routed", "oracle", "random"];

export interface PolicyPoint {
  accuracy: number | null;
  costCny: number | null;
  strongShare: number | null;
}

export interface SweepPoint {
  threshold: number;
  accuracy: number;
  costCny: number;
  onGrid: boolean;
}

export interface SourceMetrics {
  source: string;
  n: number | null;
  routedAccuracy: number | null;
  strongAccuracy: number | null;
  cheapAccuracy: number | null;
  savingsPercent: number | null;
  strongShare: number | null;
}

export interface MetricsView {
  split: "val" | "test";
  n: number | null;
  threshold: number | null;
  thresholdFrom: string | null;
  /** When tuned on validation: the accuracy below always-strong allowed (0.01 = 1 point). */
  maxAccDrop: number | null;
  /** When tuned: no threshold stayed within that drop, so the most accurate one was taken. */
  tuningFallback: boolean;
  policies: Partial<Record<PolicyName, PolicyPoint>>;
  savingsCny: number | null;
  savingsPercent: number | null;
  accuracyDelta: number | null;
  strongShare: number | null;
  auc: number | null;
  sweep: SweepPoint[];
  sources: SourceMetrics[];
}

/** The test operating curve with its two named points (lib/operating.ts). */
export interface OperatingPoint {
  threshold: number;
  accuracy: number;
  costCny: number;
  savingsPercent: number;
}
export interface OperatingCurve {
  points: OperatingPoint[];
  tuned: OperatingPoint | null;
  reference: OperatingPoint | null;
  strongAccuracy: number | null;
}

/** The router's scores on a split, binned per label (lib/histogram.ts). */
export interface ScoreHistogram {
  bins: number;
  labels: { label: string; n: number; counts: number[] }[];
}
