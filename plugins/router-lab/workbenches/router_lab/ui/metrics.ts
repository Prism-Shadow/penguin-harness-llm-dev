/**
 * Reads the pipeline's metrics file (`router-lab evaluate --out`) into what the Evaluate tab
 * draws. The file states accuracy and shares as fractions and `savings_pct` in percent; this
 * view turns every share into a fraction.
 */
export type PolicyName = "all_flash" | "all_hy4" | "routed" | "oracle" | "random";

export const POLICIES: readonly PolicyName[] = ["all_flash", "all_hy4", "routed", "oracle", "random"];

export interface PolicyPoint {
  accuracy: number | null;
  costCny: number | null;
  hy4Share: number | null;
}

export interface SweepPoint {
  threshold: number;
  accuracy: number;
  costCny: number;
}

export interface SourceMetrics {
  source: string;
  n: number | null;
  routedAccuracy: number | null;
  hy4Accuracy: number | null;
  flashAccuracy: number | null;
  savingsPct: number | null;
  hy4Share: number | null;
}

export interface MetricsView {
  split: "val" | "test";
  n: number | null;
  threshold: number | null;
  /** `val` when the threshold was tuned on validation, `fixed` otherwise. */
  thresholdFrom: string | null;
  policies: Partial<Record<PolicyName, PolicyPoint>>;
  savingsCny: number | null;
  savingsPct: number | null;
  accuracyDelta: number | null;
  hy4Share: number | null;
  auc: number | null;
  sweep: SweepPoint[];
  sources: SourceMetrics[];
}

type Obj = Record<string, unknown>;

const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const field = (o: unknown, key: string): number | null => (isObj(o) ? num(o[key]) : null);
const percent = (v: number | null) => (v === null ? null : v / 100);

function policy(p: unknown): PolicyPoint | undefined {
  if (!isObj(p)) return undefined;
  return { accuracy: field(p, "accuracy"), costCny: field(p, "cost_cny"), hy4Share: field(p, "hy4_share") };
}

export function readMetrics(raw: unknown): MetricsView | null {
  if (!isObj(raw)) return null;
  const policies: Partial<Record<PolicyName, PolicyPoint>> = {};
  const holder = isObj(raw.policies) ? raw.policies : {};
  for (const name of POLICIES) {
    const p = policy(holder[name]);
    if (p) policies[name] = p;
  }
  const sweep: SweepPoint[] = [];
  for (const row of Array.isArray(raw.sweep) ? (raw.sweep as unknown[]) : []) {
    const threshold = field(row, "threshold");
    const accuracy = field(row, "accuracy");
    const costCny = field(row, "cost_cny");
    if (threshold !== null && accuracy !== null && costCny !== null) sweep.push({ threshold, accuracy, costCny });
  }
  const sources: SourceMetrics[] = [];
  if (isObj(raw.per_source))
    for (const [source, row] of Object.entries(raw.per_source)) {
      const routed = isObj(row) ? row.routed : null;
      sources.push({
        source,
        n: field(row, "n"),
        routedAccuracy: field(routed, "accuracy"),
        hy4Accuracy: field(isObj(row) ? row.all_hy4 : null, "accuracy"),
        flashAccuracy: field(isObj(row) ? row.all_flash : null, "accuracy"),
        savingsPct: percent(field(routed, "savings_pct")),
        hy4Share: field(routed, "hy4_share"),
      });
    }
  return {
    split: raw.split === "val" ? "val" : "test",
    n: num(raw.n),
    threshold: num(raw.threshold),
    thresholdFrom: typeof raw.threshold_from === "string" ? raw.threshold_from : null,
    policies,
    savingsCny: num(raw.savings_cny),
    savingsPct: percent(num(raw.savings_pct)),
    accuracyDelta: num(raw.accuracy_delta_vs_hy4),
    hy4Share: num(raw.hy4_share),
    auc: num(raw.auc),
    sweep: sweep.sort((a, b) => a.threshold - b.threshold),
    sources,
  };
}
