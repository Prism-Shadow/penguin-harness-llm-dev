/**
 * The router's scorer (`tools/score.py`), its arithmetic without a model:
 *
 * - The score is the expected value over the labels' values, weighted by their sequence
 *   probabilities renormalised over the four labels, so it is continuous and stays in [0, 1].
 * - An answer is scored up to and including its end-of-turn token, never past it; a single-token
 *   label (the count and binary targets) is read from the first answer token, and must be one token.
 * - A prompt too long for the context keeps its head and leaves room for the answer, as a
 *   training row is cut.
 * - The scorer reads the last user message, as the gateway sends it.
 * - Checkpoint selection ranks by validation AUC, computed as the pipeline's evaluation does, and
 *   breaks a tie by validation loss.
 */
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const TOOLS = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "tools");

/** Calls one of score.py's functions with JSON arguments and returns its JSON result. */
function call(fn: string, ...args: unknown[]): unknown {
  const code = `import json, sys; sys.path.insert(0, ${JSON.stringify(TOOLS)}); import score; print(json.dumps(score.${fn}(*json.loads(sys.argv[1]))))`;
  return JSON.parse(execFileSync("python3", ["-c", code, JSON.stringify(args)], { encoding: "utf8" }));
}

describe("the expected-value score", () => {
  const values = [0, 0.33, 0.67, 1];

  it("weights each label's value by its renormalised probability", () => {
    const logp = [Math.log(0.4), Math.log(0.1), Math.log(0.1), Math.log(0.2)];
    const [score, probs] = call("expected_score", logp, values) as [number, number[]];
    expect(probs.map((p) => Number(p.toFixed(6)))).toEqual([0.5, 0.125, 0.125, 0.25]);
    expect(score).toBeCloseTo(0.125 * 0.33 + 0.125 * 0.67 + 0.25, 9);
  });

  it("is the same for log-probabilities shifted together, however small they are", () => {
    const [a] = call("expected_score", [-1, -2, -3, -4], values) as [number];
    const [b] = call("expected_score", [-1001, -1002, -1003, -1004], values) as [number];
    expect(b).toBeCloseTo(a, 12);
  });

  it("runs from 0 for a sure 0.00 to 1 for a sure 1.00", () => {
    expect((call("expected_score", [0, -80, -80, -80], values) as [number])[0]).toBeCloseTo(0, 12);
    expect((call("expected_score", [-80, -80, -80, 0], values) as [number])[0]).toBeCloseTo(1, 12);
  });

  it("refuses a log-probability count that does not match the labels", () => {
    expect(() => call("expected_score", [0, 0], values)).toThrow();
  });

  it("reads each label's value from the label itself", () => {
    expect(call("label_values", ["0.00", "0.33", "0.67", "1.00"])).toEqual(values);
  });
});

describe("choosing a checkpoint", () => {
  it("computes the AUC as the evaluation does: average ranks for ties, none without both classes", () => {
    expect(call("auc", [0.1, 0.4, 0.35, 0.8], [false, false, true, true])).toBe(0.75);
    expect(call("auc", [0.5, 0.5, 0.5], [false, true, false])).toBe(0.5);
    expect(call("auc", [0.2, 0.9], [true, true])).toBeNull();
  });

  it("counts a question as positive when the cheap tier's first answer was wrong", () => {
    expect(call("cheap_wrong", { cheap: { correct: false } })).toBe(true);
    expect(call("cheap_wrong", { flash: { correct: true } })).toBe(false);
    expect(call("cheap_wrong", { strong: { correct: true } })).toBeNull();
  });

  it("keeps the highest validation AUC, a tie going to the lower validation loss", () => {
    const pick = (cs: unknown[]) => (call("choose", cs) as { step: number } | null)?.step;
    expect(pick([{ step: 29, val_auc: 0.61, eval_loss: 0.2 }, { step: 58, val_auc: 0.68, eval_loss: 0.25 }, { step: 87, val_auc: 0.64, eval_loss: 0.18 }])).toBe(58);
    expect(pick([{ step: 29, val_auc: 0.66, eval_loss: 0.21 }, { step: 58, val_auc: 0.66, eval_loss: 0.19 }])).toBe(58);
    expect(pick([{ step: 29, val_auc: null, eval_loss: 0.2 }])).toBeUndefined();
  });
});

describe("what is scored", () => {
  it("scores an answer up to and including its end-of-turn token", () => {
    expect(call("cut_at_end", [15, 13, 15, 15, 99, 198], 99)).toEqual([15, 13, 15, 15, 99]);
    expect(call("cut_at_end", [15, 13], 99)).toEqual([15, 13]);
  });

  it("reads a single-token label's one token, and refuses a label that is not one token", () => {
    // Answers as the template encodes them, cut at the end of turn (id 99).
    expect(call("single_tokens", ["0", "1", "2", "3"], [[15, 99], [16, 99], [17, 99], [18, 99]], 99)).toEqual([15, 16, 17, 18]);
    expect(() => call("single_tokens", ["0.33"], [[15, 13, 18, 18, 99]], 99)).toThrow();
  });

  it("keeps a long prompt's head and leaves room for the answer", () => {
    expect(call("fit_prompt", [1, 2, 3, 4, 5, 6], 2, 5)).toEqual([1, 2, 3]);
    expect(call("fit_prompt", [1, 2, 3], 2, 2048)).toEqual([1, 2, 3]);
  });

  it("reads the last user message, as text or text parts", () => {
    expect(call("user_text", [{ role: "system", content: "s" }, { role: "user", content: "first" }, { role: "assistant", content: "a" }, { role: "user", content: "last" }])).toBe("last");
    expect(call("user_text", [{ role: "user", content: [{ type: "text", text: "a" }, { type: "image_url" }, { type: "text", text: "b" }] }])).toBe("a\nb");
    expect(() => call("user_text", [{ role: "system", content: "s" }])).toThrow();
  });

  it("builds a dataset row's question as training did: instruction, a newline, input", () => {
    expect(call("row_text", { instruction: "Rate it.", input: "What is 2 + 2?" })).toBe("Rate it.\nWhat is 2 + 2?");
    expect(call("row_text", { instruction: "Rate it.", input: "" })).toBe("Rate it.");
  });
});
