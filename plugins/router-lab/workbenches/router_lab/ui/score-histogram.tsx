/**
 * The router's scores per label: one row per label (the share of the cheap tier's three answers
 * that were wrong), each a strip of ten bars over [0, 1] holding that label's share of questions
 * in each tenth, on one scale across the rows, with the threshold drawn through all of them. A
 * router that has learned puts the 0.00 row on the left and the 1.00 row on the right.
 */
import type { ScoreHistogram as Histogram } from "./metrics.js";

const ROW = 34;
const LEFT = 92;
const RIGHT = 8;
const AXIS = 30;

export function ScoreHistogram({
  histogram,
  threshold,
  width,
  caption,
  rowLabel,
  binTitle,
}: {
  histogram: Histogram;
  threshold: number | null;
  width: number;
  caption: string;
  rowLabel: (label: string, n: number) => string;
  binTitle: (label: string, from: string, to: string, count: number) => string;
}) {
  const plot = Math.max(40, width - LEFT - RIGHT);
  const height = histogram.labels.length * ROW + AXIS;
  const shares = histogram.labels.map((l) => l.counts.map((c) => (l.n > 0 ? c / l.n : 0)));
  const top = Math.max(0.0001, ...shares.flat());
  const bar = plot / histogram.bins;
  const x = (v: number) => LEFT + v * plot;
  return (
    <svg className="rl-curve" width={width} height={height} role="img" aria-label={caption}>
      {histogram.labels.map((l, row) => {
        const base = (row + 1) * ROW - 6;
        return (
          <g key={l.label}>
            <text x={0} y={base - 6} className="rl-curve-tick">
              {rowLabel(l.label, l.n)}
            </text>
            <line x1={LEFT} x2={LEFT + plot} y1={base} y2={base} className="rl-curve-grid" />
            {l.counts.map((count, i) => {
              const h = (shares[row]![i]! / top) * (ROW - 10);
              return (
                <rect key={i} x={LEFT + i * bar + 1} y={base - h} width={Math.max(1, bar - 2)} height={h} fill="var(--ui-chart-1)">
                  <title>{binTitle(l.label, (i / histogram.bins).toFixed(1), ((i + 1) / histogram.bins).toFixed(1), count)}</title>
                </rect>
              );
            })}
          </g>
        );
      })}
      {threshold !== null ? (
        <line x1={x(threshold)} x2={x(threshold)} y1={4} y2={histogram.labels.length * ROW} stroke="var(--ui-fg-muted)" strokeDasharray="3 3" />
      ) : null}
      {[0, 0.5, 1].map((t) => (
        <text key={t} x={x(t)} y={histogram.labels.length * ROW + 14} textAnchor="middle" className="rl-curve-tick">
          {t.toFixed(1)}
        </text>
      ))}
      <text x={LEFT + plot / 2} y={height - 2} textAnchor="middle" className="rl-curve-caption">
        {caption}
      </text>
    </svg>
  );
}
