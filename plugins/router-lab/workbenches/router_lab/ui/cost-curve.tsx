/**
 * The cost–accuracy curve: the threshold sweep as a line through every threshold evaluated, with
 * a dot on each threshold of the 0.05 grid (labelled at 0, 0.5 and 1), with the four policies marked by shape and named beside their mark, so points
 * that coincide stay readable, and optionally a reference point (on test: the threshold chosen on
 * test, shown as a muted cross). Colours are the theme's chart tokens.
 */
import type { MetricsView, PolicyName } from "./metrics.js";

const M = { left: 48, right: 120, top: 22, bottom: 40 };

type Shape = "square" | "diamond" | "triangle" | "ring" | "cross";

const SHAPES: Partial<Record<PolicyName, { slot: number; shape: Shape }>> = {
  cheap: { slot: 2, shape: "square" },
  strong: { slot: 3, shape: "diamond" },
  oracle: { slot: 4, shape: "triangle" },
  routed: { slot: 5, shape: "ring" },
};

function niceTicks(min: number, max: number, count: number): number[] {
  const span = max - min || 1;
  const raw = span / count;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

function Mark({ x, y, shape, color }: { x: number; y: number; shape: Shape; color: string }) {
  const r = 6;
  if (shape === "cross")
    return <path d={`M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}`} stroke={color} strokeWidth={2.5} />;
  if (shape === "square") return <rect x={x - r} y={y - r} width={r * 2} height={r * 2} fill={color} />;
  if (shape === "diamond") return <path d={`M${x} ${y - r - 1}L${x + r + 1} ${y}L${x} ${y + r + 1}L${x - r - 1} ${y}Z`} fill={color} />;
  if (shape === "triangle") return <path d={`M${x} ${y - r - 1}L${x + r + 1} ${y + r}L${x - r - 1} ${y + r}Z`} fill={color} />;
  return <circle cx={x} cy={y} r={r + 1} fill="none" stroke={color} strokeWidth={2.5} />;
}

export function CostCurve({
  view,
  width,
  labels,
  captions,
  reference,
}: {
  view: MetricsView;
  width: number;
  labels: Record<PolicyName, string>;
  captions: { x: string; y: string; sweep: string };
  reference?: { costCny: number; accuracy: number; label: string } | null;
}) {
  const height = 280;
  const pts = [
    ...view.sweep.map((p) => [p.costCny, p.accuracy] as const),
    ...Object.values(view.policies).flatMap((p) => (p?.costCny != null && p.accuracy != null ? [[p.costCny, p.accuracy] as const] : [])),
  ];
  if (pts.length === 0 || width < 200) return null;
  const maxX = Math.max(...pts.map((p) => p[0])) * 1.08 || 1;
  const minY = Math.max(0, Math.min(...pts.map((p) => p[1])) - 0.05);
  const maxY = Math.min(1, Math.max(...pts.map((p) => p[1])) + 0.05);
  const w = width - M.left - M.right;
  const h = height - M.top - M.bottom;
  const sx = (v: number) => M.left + (v / maxX) * w;
  const sy = (v: number) => M.top + (1 - (v - minY) / (maxY - minY || 1)) * h;
  const sweep = [...view.sweep].sort((a, b) => a.costCny - b.costCny);
  const labelled = new Set([0, 0.5, 1]);
  // Policy names in a column to the right of the plot, each at its mark's height (pushed apart
  // so none overlaps another) with a leader line, so marks that coincide stay readable.
  const order: PolicyName[] = ["strong", "oracle", "routed", "cheap"];
  type Placed = { key: string; label: string; color: string; shape: Shape; x: number; y: number };
  const marks: Placed[] = order.flatMap((name) => {
    const p = view.policies[name];
    const s = SHAPES[name];
    return s && p?.costCny != null && p.accuracy != null
      ? [{ key: name, label: labels[name], color: `var(--ui-chart-${s.slot})`, shape: s.shape, x: sx(p.costCny), y: sy(p.accuracy) }]
      : [];
  });
  if (reference) marks.push({ key: "reference", label: reference.label, color: "var(--ui-fg-muted)", shape: "cross", x: sx(reference.costCny), y: sy(reference.accuracy) });
  marks.sort((a, b) => a.y - b.y);
  const lx = M.left + w + 14;
  const placed: (Placed & { ly: number })[] = [];
  for (const m of marks) {
    const above = placed[placed.length - 1];
    placed.push({ ...m, ly: above && m.y - above.ly < 15 ? above.ly + 15 : m.y });
  }
  // Thresholds 0, 0.5 and 1 are labelled on the line, unless the label would sit on a policy's
  // mark or on another threshold's label (two thresholds often share one point).
  const sweepLabels: { threshold: number; x: number; y: number }[] = [];
  for (const p of sweep) {
    if (!labelled.has(p.threshold)) continue;
    const x = sx(p.costCny);
    const y = sy(p.accuracy);
    if (placed.some((m) => Math.abs(m.x - x) < 40 && Math.abs(m.y - y) < 24)) continue;
    if (sweepLabels.some((l) => Math.abs(l.x - x) < 40 && Math.abs(l.y - y) < 16)) continue;
    sweepLabels.push({ threshold: p.threshold, x, y });
  }
  return (
    <svg className="rl-curve" width={width} height={height} role="img" aria-label={`${captions.y} / ${captions.x}`}>
      {niceTicks(minY, maxY, 4).map((t) => (
        <g key={`y${t}`}>
          <line x1={M.left} x2={M.left + w} y1={sy(t)} y2={sy(t)} className="rl-curve-grid" />
          <text x={M.left - 6} y={sy(t) + 4} textAnchor="end" className="rl-curve-tick">
            {`${Math.round(t * 100)}%`}
          </text>
        </g>
      ))}
      {niceTicks(0, maxX, 5).map((t) => (
        <text key={`x${t}`} x={sx(t)} y={M.top + h + 16} textAnchor="middle" className="rl-curve-tick">
          {`¥${t.toFixed(t < 1 ? 2 : 1)}`}
        </text>
      ))}
      <text x={M.left + w / 2} y={height - 4} textAnchor="middle" className="rl-curve-caption">
        {captions.x}
      </text>
      <text x={12} y={M.top + h / 2} textAnchor="middle" className="rl-curve-caption" transform={`rotate(-90 12 ${M.top + h / 2})`}>
        {captions.y}
      </text>
      <line x1={M.left + 4} x2={M.left + 22} y1={M.top + 2} y2={M.top + 2} stroke="var(--ui-chart-1)" strokeWidth={2} />
      <text x={M.left + 28} y={M.top + 6} className="rl-curve-tick">
        {captions.sweep}
      </text>
      {sweep.length > 1 ? (
        <polyline points={sweep.map((p) => `${sx(p.costCny)},${sy(p.accuracy)}`).join(" ")} fill="none" stroke="var(--ui-chart-1)" strokeWidth={2} />
      ) : null}
      {sweep.filter((p) => p.onGrid).map((p) => (
        <g key={p.threshold}>
          <circle cx={sx(p.costCny)} cy={sy(p.accuracy)} r={2.5} fill="var(--ui-chart-1)">
            <title>{`${captions.sweep} ${p.threshold.toFixed(2)}: ${(p.accuracy * 100).toFixed(1)}%, ¥${p.costCny.toFixed(3)}`}</title>
          </circle>
          {sweepLabels.some((l) => l.threshold === p.threshold) ? (
            <text x={sx(p.costCny) + 5} y={sy(p.accuracy) + 14} className="rl-curve-tick">
              {`t=${p.threshold}`}
            </text>
          ) : null}
        </g>
      ))}
      {placed.map(({ key, label, color, shape, x, y, ly }) => (
        <g key={key}>
          <line x1={x + 8} y1={y} x2={lx - 4} y2={ly} className="rl-curve-leader" />
          <Mark x={x} y={y} shape={shape} color={color} />
          <text x={lx} y={ly + 4} className="rl-curve-label" fill={color}>
            {label}
          </text>
        </g>
      ))}
    </svg>
  );
}
