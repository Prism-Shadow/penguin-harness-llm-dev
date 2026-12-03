/**
 * A metrics file (`router-lab evaluate --out`) in the tiers' words, with one name per number,
 * whatever the pipeline called the policies (`all_flash` / `all_hy4` from the first labeling,
 * the tiers' names since): what the page draws and what the Agent reads.
 *
 * Accuracies and shares are fractions in [0, 1]; `savingsPercent` is a percent; costs are CNY.
 */
export type PolicyName = "cheap" | "strong" | "routed" | "oracle" | "random";

export const POLICIES: readonly PolicyName[] = ["cheap", "strong", "routed", "oracle", "random"];

export interface PolicyPoint {
  accuracy: number | null;
  costCny: number | null;
  /** The share of questions sent to the strong tier. */
  strongShare: number | null;
}

export interface SweepPoint {
  threshold: number;
  accuracy: number;
  costCny: number;
  /** On the fixed 0.05 grid, which every run's curve shares (the rest are the scores' own values). */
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

export interface MetricsSummary {
  split: "val" | "test";
  n: number | null;
  /** The routing threshold: a score above it goes to the strong tier. */
  threshold: number | null;
  /** `val` when the threshold was tuned on validation, `fixed` otherwise. */
  thresholdFrom: string | null;
  /** When tuned: the accuracy below always-strong on validation the threshold was allowed to give up. */
  maxAccDrop: number | null;
  /** When tuned: no threshold stayed within that drop, so the most accurate one was taken. */
  tuningFallback: boolean;
  /** Each policy: always cheap, always strong, routed, the oracle, random at the routed share. */
  policies: Partial<Record<PolicyName, PolicyPoint>>;
  /** cost(always strong) − cost(routed). */
  savingsCny: number | null;
  savingsPercent: number | null;
  /** accuracy(routed) − accuracy(always strong); negative means the router lost accuracy. */
  accuracyDelta: number | null;
  strongShare: number | null;
  auc: number | null;
  sweep: SweepPoint[];
  sources: SourceMetrics[];
}

type Obj = Record<string, unknown>;

const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const field = (o: unknown, key: string): number | null => (isObj(o) ? num(o[key]) : null);
const firstNum = (o: unknown, ...keys: string[]): number | null => {
  for (const key of keys) {
    const v = field(o, key);
    if (v !== null) return v;
  }
  return null;
};
const strongShareOf = (o: unknown) => firstNum(o, "strong_share", "high_share", "hy4_share");

/** The names a policy may carry in the file. */
const ALIASES: Record<PolicyName, readonly string[]> = {
  cheap: ["all_cheap", "all_low", "all_flash"],
  strong: ["all_strong", "all_high", "all_hy4"],
  routed: ["routed"],
  oracle: ["oracle"],
  random: ["random"],
};

function policyOf(holder: unknown, name: PolicyName): Obj | null {
  if (!isObj(holder)) return null;
  for (const alias of ALIASES[name]) if (isObj(holder[alias])) return holder[alias] as Obj;
  return null;
}

export function summarizeMetrics(raw: unknown, split: "val" | "test"): MetricsSummary | null {
  if (!isObj(raw)) return null;
  const policies: Partial<Record<PolicyName, PolicyPoint>> = {};
  for (const name of POLICIES) {
    const p = policyOf(raw.policies, name);
    if (p) policies[name] = { accuracy: field(p, "accuracy"), costCny: field(p, "cost_cny"), strongShare: strongShareOf(p) };
  }
  const sweep: SweepPoint[] = [];
  for (const row of Array.isArray(raw.sweep) ? (raw.sweep as unknown[]) : []) {
    const threshold = field(row, "threshold");
    const accuracy = field(row, "accuracy");
    const costCny = field(row, "cost_cny");
    // Older metrics have only the grid, without the flag.
    const onGrid = isObj(row) && typeof row.on_grid === "boolean" ? row.on_grid : Math.abs(Math.round((threshold ?? 0) * 20) - (threshold ?? 0) * 20) < 1e-9;
    if (threshold !== null && accuracy !== null && costCny !== null) sweep.push({ threshold, accuracy, costCny, onGrid });
  }
  const sources: SourceMetrics[] = [];
  if (isObj(raw.per_source))
    for (const [source, row] of Object.entries(raw.per_source)) {
      const routed = policyOf(row, "routed");
      sources.push({
        source,
        n: field(row, "n"),
        routedAccuracy: field(routed, "accuracy"),
        strongAccuracy: field(policyOf(row, "strong"), "accuracy"),
        cheapAccuracy: field(policyOf(row, "cheap"), "accuracy"),
        savingsPercent: field(routed, "savings_pct"),
        strongShare: strongShareOf(routed),
      });
    }
  return {
    split,
    n: num(raw.n),
    threshold: num(raw.threshold),
    thresholdFrom: typeof raw.threshold_from === "string" ? raw.threshold_from : null,
    maxAccDrop: field(raw.tuning, "max_acc_drop"),
    tuningFallback: isObj(raw.tuning) && typeof raw.tuning.rule === "string" && raw.tuning.rule.startsWith("no threshold"),
    policies,
    savingsCny: num(raw.savings_cny),
    savingsPercent: num(raw.savings_pct),
    accuracyDelta: firstNum(raw, "accuracy_delta_vs_strong", "accuracy_delta_vs_high", "accuracy_delta_vs_hy4"),
    strongShare: strongShareOf(raw),
    auc: num(raw.auc),
    sweep: sweep.sort((a, b) => a.threshold - b.threshold),
    sources: sources.sort((a, b) => a.source.localeCompare(b.source)),
  };
}
