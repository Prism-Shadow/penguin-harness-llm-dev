/**
 * The curves' arithmetic.
 *
 * Given a metric's points, when the page smooths them, picks a cursor step or lays out an axis,
 * then smoothing never invents a trend (a flat series stays flat, weight 0 changes nothing) and
 * the cursor lands on the nearest logged step.
 */
import { describe, expect, it } from "vitest";
import { nearest, niceTicks, paddedRange, pick, smooth } from "../workbenches/llamaboard/ui/series.js";

describe("smoothing", () => {
  it("leaves the values as they are at weight 0", () => {
    const pts = [[1, 3], [2, 1], [3, 2]] as const;
    expect(smooth(pts, 0)).toEqual(pts);
  });

  it("keeps a constant series constant from its first point (no start-up bias)", () => {
    const out = smooth([[1, 5], [2, 5], [3, 5], [4, 5]], 0.9);
    for (const [, y] of out) expect(y).toBeCloseTo(5, 10);
  });

  it("starts at exactly the first value, so a run with one logged step draws a flat point", () => {
    expect(smooth([[1, 3]], 0.6)).toEqual([[1, 3]]);
  });

  it("damps a spike and drops values that are not numbers", () => {
    const out = smooth([[1, 1], [2, 1], [3, 10], [4, Number.NaN], [5, 1]], 0.6);
    expect(out.map(([x]) => x)).toEqual([1, 2, 3, 5]);
    expect(out[2]![1]).toBeLessThan(10);
    expect(out[2]![1]).toBeGreaterThan(1);
  });
});

describe("picking a metric", () => {
  it("takes the steps that logged it, skipping the ones that did not", () => {
    const rows = [
      { step: 1, loss: 2, evalLoss: null },
      { step: 2, loss: null, evalLoss: 1.5 },
      { step: 3, loss: 1, evalLoss: null },
    ];
    expect(pick(rows, "loss")).toEqual([[1, 2], [3, 1]]);
    expect(pick(rows, "evalLoss")).toEqual([[2, 1.5]]);
  });
});

describe("the cursor and the axes", () => {
  it("snaps to the nearest logged step", () => {
    const pts = [[10, 0], [20, 0], [40, 0]] as const;
    expect(nearest(pts, 26)).toBe(1);
    expect(nearest(pts, 31)).toBe(2);
    expect(nearest(pts, -5)).toBe(0);
    expect(nearest([], 3)).toBe(-1);
  });

  it("lays round ticks over the range and widens a flat range", () => {
    expect(niceTicks(0, 1, 4)).toEqual([0, 0.25, 0.5, 0.75, 1]);
    expect(niceTicks(0, 300, 5)).toEqual([0, 100, 200, 300]);
    expect(niceTicks(1, 30, 5)).toEqual([10, 20, 30]);
    expect(paddedRange([2, 2])).toEqual([1.8, 2.2]);
    expect(paddedRange([])).toBeNull();
  });

  it("never loops on a range a few rounding steps wide, and caps the tick count", () => {
    const [lo, hi] = paddedRange([3, 3.0000000000000004])!;
    expect(hi - lo).toBeGreaterThan(0.5);
    expect(niceTicks(3, 3.0000000000000004, 4).length).toBeLessThanOrEqual(50);
    expect(niceTicks(0, 1e9, 1e12).length).toBeLessThanOrEqual(50);
  });
});
