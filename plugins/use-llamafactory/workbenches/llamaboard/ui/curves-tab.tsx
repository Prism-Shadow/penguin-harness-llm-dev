/**
 * Curves, after LlamaBoard's loss plot: the training loss, the eval loss, the learning rate and
 * the gradient norm of the chosen runs, overlaid to compare, with one smoothing control for the
 * noisy two. Polls while any chosen run is running.
 */
import { Checkbox, EmptyState, Slider } from "@prismshadow/penguin-ui";
import { get, runPath } from "./api.js";
import { CurveChart } from "./curve-chart.js";
import type { CurveSeries } from "./curve-chart.js";
import { compact, fixed, progress, rate } from "./format.js";
import { usePoll, useWidth } from "./hooks.js";
import { pick, smooth } from "./series.js";
import type { Strings } from "./strings.js";
import type { CurvePoint, RunCurves, RunSummary } from "./types.js";
import { StatusBadge } from "./runs-tab.js";

const color = (i: number) => `var(--ui-chart-${(i % 8) + 1})`;

type Metric = "loss" | "evalLoss" | "lr" | "gradNorm";

export function CurvesTab({
  s,
  runs,
  chosen,
  setChosen,
  smoothing,
  setSmoothing,
}: {
  s: Strings;
  runs: RunSummary[];
  chosen: string[];
  setChosen: (next: string[]) => void;
  smoothing: number;
  setSmoothing: (next: number) => void;
}) {
  const shown = chosen.filter((name) => runs.some((r) => r.name === name));
  const anyRunning = runs.some((r) => shown.includes(r.name) && r.status === "running");
  const statusKey = runs
    .filter((r) => shown.includes(r.name))
    .map((r) => `${r.name}:${r.status}:${r.step ?? ""}`)
    .join(",");
  const [loaded] = usePoll(
    () => Promise.all(shown.map((name) => get<RunCurves>(runPath(name, "/curves")))),
    anyRunning ? 3000 : 0,
    [shown.join(","), statusKey],
  );
  const toggle = (name: string, on: boolean) => setChosen(on ? [...shown, name] : shown.filter((n) => n !== name));

  const curves = loaded.state === "ready" ? loaded.value : [];
  const series = (metric: Metric): CurveSeries[] =>
    curves.flatMap((c) => {
      const i = shown.indexOf(c.run);
      const raw = pick<CurvePoint>(c.points, metric);
      if (raw.length === 0) return [];
      const smoothed = (metric === "loss" || metric === "gradNorm") && smoothing > 0;
      return [
        {
          key: c.run,
          label: c.run,
          color: color(i),
          points: smoothed ? smooth(raw, smoothing) : raw,
          raw: smoothed ? raw : undefined,
          dots: metric === "evalLoss",
        },
      ];
    });
  // One step axis for the four charts, so a metric logged less often lines up with the rest.
  const steps = curves.flatMap((c) => c.points.map((p) => p.step));
  const xDomain: readonly [number, number] | undefined = steps.length > 0 ? [Math.min(...steps), Math.max(...steps)] : undefined;
  const single = shown.length === 1 ? runs.find((r) => r.name === shown[0]) : undefined;
  const notes = [
    curves.some((c) => c.downsampled) ? s.curves.thinned : null,
    curves.some((c) => c.truncated) ? s.curves.truncated : null,
  ].filter((n): n is string => n !== null);

  const chart = (metric: Metric, title: string, fmtY: (v: number) => string, emptyNote?: string) => (
    <ChartCell title={title} lines={series(metric)} fmtY={fmtY} xLabel={s.curves.step} xDomain={xDomain} empty={emptyNote ?? s.curves.noPoints} />
  );

  return (
    <div className="lf-stack">
      <div className="lf-controls">
        <div className="lf-chips" role="group" aria-label={s.pick.compare}>
          {runs.map((run) => {
            const i = shown.indexOf(run.name);
            return (
              <label key={run.name} className="lf-chip">
                <Checkbox checked={i >= 0} onChange={(on) => toggle(run.name, on)} size="sm" />
                <span className="lf-swatch" style={{ background: i >= 0 ? color(i) : "var(--ui-line)" }} />
                <span className="lf-mono">{run.name}</span>
              </label>
            );
          })}
        </div>
        <div className="lf-smooth">
          <Slider label={s.pick.smoothing} value={smoothing} onChange={setSmoothing} min={0} max={0.99} step={0.01} decimals={2} />
        </div>
      </div>
      {single ? (
        <div className="lf-runline">
          <StatusBadge s={s} run={single} />
          <span className="lf-num">{progress(single.step, single.totalSteps)}</span>
          {single.remaining ? <span className="lf-muted">{s.curves.remaining(single.remaining)}</span> : null}
          {single.statusDetail && single.status !== "running" ? <span className="lf-muted lf-clip">{single.statusDetail}</span> : null}
        </div>
      ) : null}
      {shown.length === 0 ? (
        <EmptyState title={s.noRunSelected} dashed />
      ) : (
        <div className="lf-charts">
          {chart("loss", s.curves.loss, (v) => fixed(v, 3))}
          {chart("evalLoss", s.curves.evalLoss, (v) => fixed(v, 3))}
          {chart("lr", s.curves.lr, rate)}
          {chart("gradNorm", s.curves.gradNorm, compact, s.curves.noGradNorm)}
        </div>
      )}
      {shown.length > 0 ? (
        <p className="lf-muted lf-note">{[smoothing > 0 ? s.curves.rawHint : null, ...notes].filter(Boolean).join(" ")}</p>
      ) : null}
    </div>
  );
}

/** One chart in the grid, drawn at the width its cell has. */
function ChartCell({
  title,
  lines,
  fmtY,
  xLabel,
  xDomain,
  empty,
}: {
  title: string;
  lines: CurveSeries[];
  fmtY: (v: number) => string;
  xLabel: string;
  xDomain?: readonly [number, number];
  empty: string;
}) {
  const [ref, width] = useWidth<HTMLElement>();
  return (
    <section ref={ref} className="lf-cell">
      <h3 className="lf-h3">{title}</h3>
      {lines.length > 0 && width > 0 ? (
        <CurveChart title={title} series={lines} width={width} fmtY={fmtY} fmtX={compact} xLabel={xLabel} xDomain={xDomain} />
      ) : (
        <div className="lf-chart-empty lf-muted">{empty}</div>
      )}
    </section>
  );
}
