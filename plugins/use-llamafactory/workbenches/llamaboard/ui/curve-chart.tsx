/**
 * One metric over training steps, for one or several runs: each run a line in its palette slot,
 * drawn smoothed over its faint raw values when smoothing is on, on a numeric step axis so runs
 * logged at different steps line up. Pointing at the plot draws a cursor at the nearest logged
 * step and lists every run's value there. Colours and fonts are the theme's tokens.
 */
import { useState } from "react";
import type { PointerEvent } from "react";
import type { Point } from "./series.js";
import { nearest, niceTicks, paddedRange } from "./series.js";

export interface CurveSeries {
  key: string;
  label: string;
  color: string;
  /** What the line draws: the smoothed values, or the raw ones. */
  points: readonly Point[];
  /** The raw values under a smoothed line; the cursor reads these. */
  raw?: readonly Point[];
  /** Mark every point (sparse metrics such as the eval loss). */
  dots?: boolean;
}

const M = { left: 56, right: 14, top: 10, bottom: 30 };

export function CurveChart({
  title,
  series,
  width,
  height = 210,
  fmtY,
  fmtX,
  xLabel,
  xDomain,
}: {
  title: string;
  series: readonly CurveSeries[];
  width: number;
  height?: number;
  fmtY: (v: number) => string;
  fmtX: (v: number) => string;
  xLabel: string;
  /** The step range to draw over, shared by the charts side by side; the data's own range without it. */
  xDomain?: readonly [number, number];
}) {
  const [hoverX, setHoverX] = useState<number | null>(null);
  const all = series.flatMap((s) => [...s.points, ...(s.raw ?? [])]);
  const xr = all.length === 0 ? null : (xDomain ?? [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))]);
  const yr = paddedRange(all.map((p) => p[1]));
  if (xr === null || yr === null || width < 160) return null;
  const [x0, x1] = xr[0] === xr[1] ? [xr[0]! - 1, xr[1]! + 1] : [xr[0]!, xr[1]!];
  const [y0, y1] = yr;
  const w = width - M.left - M.right;
  const h = height - M.top - M.bottom;
  const sx = (v: number) => M.left + ((v - x0) / (x1 - x0)) * w;
  const sy = (v: number) => M.top + (1 - (v - y0) / (y1 - y0)) * h;
  const path = (pts: readonly Point[]) => pts.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
  const yTicks = niceTicks(y0, y1, 4).filter((t) => t >= y0 && t <= y1);
  const xTicks = niceTicks(x0, x1, Math.max(2, Math.min(6, Math.floor(w / 90)))).filter((t) => t >= x0 && t <= x1 && Number.isInteger(t));

  // The cursor snaps to the nearest step any run logged.
  const steps = [...new Set(series.flatMap((s) => (s.raw ?? s.points).map((p) => p[0])))].sort((a, b) => a - b);
  const stepPoints: Point[] = steps.map((x) => [x, 0]);
  const cursor = hoverX === null ? null : (stepPoints[nearest(stepPoints, hoverX)]?.[0] ?? null);
  const readings =
    cursor === null
      ? []
      : series.flatMap((s) => {
          const source = s.raw ?? s.points;
          const i = nearest(source, cursor);
          const hit = source[i];
          return hit && hit[0] === cursor ? [{ s, value: hit[1], y: sy((s.points[nearest(s.points, cursor)] ?? hit)[1]) }] : [];
        });

  const onMove = (event: PointerEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - box.left;
    setHoverX(x0 + (px / box.width) * (x1 - x0));
  };
  const tipLeft = cursor === null ? 0 : sx(cursor);
  const flip = tipLeft > width / 2;

  return (
    <div className="lf-chart-wrap" style={{ width, height }}>
      <svg className="lf-chart" width={width} height={height} role="img" aria-label={title}>
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line className="lf-chart-grid" x1={M.left} x2={M.left + w} y1={sy(t)} y2={sy(t)} />
            <text className="lf-chart-tick" x={M.left - 6} y={sy(t) + 4} textAnchor="end">
              {fmtY(t)}
            </text>
          </g>
        ))}
        <line className="lf-chart-axis" x1={M.left} x2={M.left + w} y1={M.top + h} y2={M.top + h} />
        {xTicks.map((t) => (
          <text key={`x${t}`} className="lf-chart-tick" x={sx(t)} y={M.top + h + 16} textAnchor="middle">
            {fmtX(t)}
          </text>
        ))}
        <text className="lf-chart-caption" x={M.left + w} y={height - 2} textAnchor="end">
          {xLabel}
        </text>
        {series.map((s) => (
          <g key={s.key}>
            {s.raw && s.raw.length > 1 ? <polyline className="lf-chart-raw" points={path(s.raw)} stroke={s.color} /> : null}
            {s.points.length > 1 ? <polyline className="lf-chart-line" points={path(s.points)} stroke={s.color} /> : null}
            {s.dots || s.points.length === 1
              ? s.points.map((p) => <circle key={p[0]} cx={sx(p[0])} cy={sy(p[1])} r={2.75} fill={s.color} />)
              : null}
          </g>
        ))}
        {cursor !== null ? (
          <g>
            <line className="lf-chart-cursor" x1={sx(cursor)} x2={sx(cursor)} y1={M.top} y2={M.top + h} />
            {readings.map((r) => (
              <circle key={r.s.key} cx={sx(cursor)} cy={r.y} r={4} fill={r.s.color} className="lf-chart-hit" />
            ))}
          </g>
        ) : null}
        <rect
          x={M.left}
          y={M.top}
          width={w}
          height={h}
          fill="transparent"
          onPointerMove={onMove}
          onPointerLeave={() => setHoverX(null)}
        />
      </svg>
      {cursor !== null && readings.length > 0 ? (
        <div className="lf-tip" style={flip ? { right: width - tipLeft + 10, top: M.top } : { left: tipLeft + 10, top: M.top }}>
          <div className="lf-tip-head">
            {xLabel} {fmtX(cursor)}
          </div>
          {readings.map((r) => (
            <div key={r.s.key} className="lf-tip-row">
              <span className="lf-swatch" style={{ background: r.s.color }} />
              <span className="lf-tip-label">{r.s.label}</span>
              <span className="lf-num">{fmtY(r.value)}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
