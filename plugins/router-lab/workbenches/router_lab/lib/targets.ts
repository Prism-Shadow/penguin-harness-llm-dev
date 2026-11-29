/**
 * What the router is trained to answer, and how its answer becomes a score in [0, 1]:
 *
 * - `strings`: the label string "0.00", "0.33", "0.67" or "1.00" (the share of the cheap tier's
 *   three samples that were wrong); the score is the expected value over the four strings by
 *   their full-sequence probabilities.
 * - `count`: one token, "0"–"3", the number of the three samples that were wrong; the score is
 *   Σ p(k)·k/3 over the first answer token's probabilities restricted to those four tokens.
 * - `binary`: one token, "1" when at least `binaryCut` (1 or 2) of the three were wrong, else "0";
 *   the score is p("1") over the first answer token restricted to the two.
 *
 * The labeled dataset always holds the strings; another target trains on a copy of the training
 * and validation splits with each answer rewritten (lib/balance.ts writes the copies).
 */
/** The label strings the labeled dataset holds, in order of difficulty. */
export const LABELS = ["0.00", "0.33", "0.67", "1.00"] as const;

export type Target = "strings" | "count" | "binary";

export interface TargetSpec {
  target: Target;
  /** For `binary`: how many of the three samples must be wrong for "1". */
  binaryCut: 1 | 2;
}

export interface TargetLabels {
  labels: string[];
  values: number[];
  /** Single-token labels, scored from the first answer token alone. */
  firstToken: boolean;
}

export function targetLabels(t: TargetSpec): TargetLabels {
  if (t.target === "count") return { labels: ["0", "1", "2", "3"], values: [0, 1 / 3, 2 / 3, 1], firstToken: true };
  if (t.target === "binary") return { labels: ["0", "1"], values: [0, 1], firstToken: true };
  return { labels: [...LABELS], values: LABELS.map(Number), firstToken: false };
}

/** The name a target adds to a derived dataset: `count`, `binary1`, `binary2`; none for strings. */
export const targetTag = (t: TargetSpec) => (t.target === "count" ? "count" : t.target === "binary" ? `binary${t.binaryCut}` : "");

/** A labeled answer ("0.67") rewritten for the target ("2" for count, "1" for binary). */
export function mapAnswer(answer: unknown, t: TargetSpec): string {
  const text = String(answer ?? "").trim();
  if (t.target === "strings") return text;
  const wrong = Math.round(Number(text) * 3);
  if (!Number.isFinite(wrong) || wrong < 0 || wrong > 3) throw new Error(`not a label: ${text}`);
  return t.target === "count" ? String(wrong) : wrong >= t.binaryCut ? "1" : "0";
}

/** A checkpoint's target from its training arguments; one trained before targets existed is `strings`. */
export function targetOf(args: Record<string, unknown>): TargetSpec {
  const target = args.target === "count" || args.target === "binary" ? args.target : "strings";
  return { target, binaryCut: args.binaryCut === 2 ? 2 : 1 };
}

/** A one-line description of the target, for the train YAML's head. */
export function targetComment(t: TargetSpec): string {
  if (t.target === "count") return "# target: count, one token 0-3 (the cheap tier's wrong samples of 3)\n";
  if (t.target === "binary") return `# target: binary, one token 1 when at least ${t.binaryCut} of the cheap tier's 3 samples were wrong, else 0\n`;
  return "";
}
