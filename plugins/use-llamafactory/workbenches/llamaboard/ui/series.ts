/**
 * The arithmetic behind the curves, kept free of React and the DOM so it is tested on its own:
 * picking a metric's points, smoothing them, and the axis ticks.
 */

export type Point = readonly [x: number, y: number];

/**
 * Exponential moving average with the start-up bias removed (TensorBoard's smoothing): weight 0
 * returns the values as they are, and a constant series stays constant at any weight. Points
 * whose value is not finite are dropped first.
 */
export function smooth(points: readonly Point[], weight: number): Point[] {
  const w = Math.min(Math.max(weight, 0), 0.999);
  const out: Point[] = [];
  let last = 0;
  let n = 0;
  for (const [x, y] of points) {
    if (!Number.isFinite(y)) continue;
    n++;
    last = last * w + (1 - w) * y;
    out.push([x, w === 0 ? y : last / (1 - w ** n)]);
  }
  return out;
}

/** The finite `key` values of `rows`, as points over their step. */
export function pick<T extends { step: number }>(rows: readonly T[], key: keyof T): Point[] {
  const out: Point[] = [];
  for (const row of rows) {
    const v = row[key];
    if (typeof v === "number" && Number.isFinite(v)) out.push([row.step, v]);
  }
  return out;
}

/** About `count` round ticks covering [min, max]. */
export function niceTicks(min: number, max: number, count: number): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  const span = max - min || Math.abs(max) || 1;
  const raw = span / Math.max(count, 1);
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** [min, max] of the values, widened a little so a line never sits on the frame. */
export function paddedRange(values: readonly number[]): [number, number] | null {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return null;
  let min = Math.min(...finite);
  let max = Math.max(...finite);
  if (min === max) {
    const pad = Math.abs(min) * 0.1 || 1;
    return [min - pad, max + pad];
  }
  const pad = (max - min) * 0.05;
  min -= pad;
  max += pad;
  return [min, max];
}

/** The index of the point whose x is nearest `x` in points sorted by x, or -1 when empty. */
export function nearest(points: readonly Point[], x: number): number {
  if (points.length === 0) return -1;
  let lo = 0;
  let hi = points.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (points[mid]![0] < x) lo = mid;
    else hi = mid;
  }
  return Math.abs(points[lo]![0] - x) <= Math.abs(points[hi]![0] - x) ? lo : hi;
}
