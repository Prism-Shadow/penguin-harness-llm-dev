/**
 * Evaluate: predict the validation and test splits with the chosen checkpoint, evaluate (the
 * threshold tuned on validation within a maximum accuracy drop, or fixed), then the cards —
 * savings against always the strong tier, routed accuracy against each tier alone, the strong
 * share, AUC — the cost–accuracy curve from the threshold sweep with the policies marked, and
 * the per-source table.
 */
import { useState } from "react";
import {
  Button,
  EmptyState,
  Input,
  RuledSection,
  Segmented,
  StatTile,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "@prismshadow/penguin-ui";
import type { TabProps } from "./app.js";
import { ApiFailure, get, post } from "./api.js";
import { cny, DASH, fixed, int, pct, signedPct } from "./format.js";
import { usePoll, useWidth } from "./hooks.js";
import { ErrorNotice, JobLine } from "./job-line.js";
import { CostCurve } from "./cost-curve.js";
import type { MetricsView, OperatingCurve, ScoreHistogram as ScoreHistogramData } from "./metrics.js";
import { ScoreHistogram } from "./score-histogram.js";
import { POLICIES } from "./metrics.js";
import type { Job } from "./types.js";

export function EvalTab({ s, t, overview, selection, checkpoints, refresh }: TabProps) {
  const run = overview.runs.find((r) => r.id === selection.run);
  const ckpt = checkpoints.find((c) => c.name === selection.checkpoint);
  const [mode, setMode] = useState<"tune" | "fixed">("tune");
  const [split, setSplit] = useState<"val" | "test">("test");
  const [threshold, setThreshold] = useState("0.5");
  // In points: the accuracy below always-strong on validation a tuned threshold may give up.
  const [maxDrop, setMaxDrop] = useState("1");
  const [busy, setBusy] = useState<"predict" | "evaluate" | null>(null);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);

  const jobsOf = (kind: Job["kind"]) => overview.jobs.filter((j) => j.kind === kind && j.run === run?.id && (j.args as { checkpoint?: string }).checkpoint === ckpt?.name);
  const predictJob = jobsOf("predict").at(-1);
  const evalJob = jobsOf("evaluate").at(-1);
  // The metrics file names: `<checkpoint>[.t<threshold>|.d<points>][.val]` (lib/steps.ts metricsName).
  const tuningPart =
    mode === "fixed"
      ? Number.isFinite(Number(threshold))
        ? `.t${Number(threshold).toFixed(2)}`
        : ""
      : maxDrop.trim() !== "" && Number.isFinite(Number(maxDrop)) && Math.abs(Number(maxDrop) - 1) > 1e-9
        ? `.d${Number(maxDrop).toFixed(1)}`
        : "";
  const metricsName = ckpt ? `${ckpt.name}${tuningPart}${split === "val" ? ".val" : ""}` : null;
  const shown = metricsName !== null && ckpt?.metrics.includes(metricsName) ? metricsName : null;

  const [metrics] = usePoll(
    () =>
      run && shown
        ? get<{ summary: MetricsView | null; histogram: ScoreHistogramData | null; operating: OperatingCurve | null }>(`/runs/${run.id}/metrics/${shown}`)
        : Promise.resolve(null),
    0,
    [run?.id, shown, evalJob?.status],
  );

  if (!run) return <EmptyState title={s.train.needRun} dashed />;
  if (!ckpt) return <EmptyState title={s.evaluate.needCheckpoint} dashed />;

  const act = async (what: "predict" | "evaluate") => {
    setBusy(what);
    setError(null);
    try {
      if (what === "predict") await post(`/runs/${run.id}/steps/predict`, { checkpoint: ckpt.name });
      else
        await post(
          `/runs/${run.id}/steps/evaluate`,
          mode === "tune"
            ? { checkpoint: ckpt.name, split, tuneOnVal: true, ...(maxDrop.trim() !== "" ? { maxAccDrop: Number(maxDrop) / 100 } : {}) }
            : { checkpoint: ckpt.name, split, threshold: Number(threshold) },
        );
      refresh();
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setBusy(null);
    }
  };

  const view = metrics.state === "ready" ? (metrics.value?.summary ?? null) : null;
  const histogram = metrics.state === "ready" ? (metrics.value?.histogram ?? null) : null;
  const operating = metrics.state === "ready" ? (metrics.value?.operating ?? null) : null;
  return (
    <div className="rl-stack">
      <RuledSection title={s.evaluate.pickTitle}>
        <div className="rl-grid rl-grid-4">
          <Input size="sm" label={s.top.checkpoint} value={ckpt.name} readOnly />
          <div className="rl-field-like">
            <span className="rl-label">{s.evaluate.split}</span>
            <Segmented
              cols={2}
              value={split}
              onChange={setSplit}
              options={[
                { value: "val", label: s.evaluate.splitVal },
                { value: "test", label: s.evaluate.splitTest },
              ]}
            />
          </div>
          <div className="rl-field-like">
            <span className="rl-label">{s.evaluate.threshold}</span>
            <Segmented
              cols={2}
              value={mode}
              onChange={setMode}
              options={[
                { value: "tune", label: s.evaluate.tune },
                { value: "fixed", label: s.evaluate.fixed },
              ]}
            />
          </div>
          {mode === "fixed" ? (
            <Input size="sm" label={s.evaluate.threshold} value={threshold} inputMode="decimal" onChange={(e) => setThreshold(e.target.value)} />
          ) : (
            <Input size="sm" label={s.evaluate.maxDrop(t)} value={maxDrop} inputMode="decimal" onChange={(e) => setMaxDrop(e.target.value)} />
          )}
        </div>
        <div className="rl-actions">
          <Button size="sm" variant="secondary" onClick={() => void act("predict")} loading={busy === "predict"} disabled={predictJob?.status === "running"}>
            {s.evaluate.predict}
          </Button>
          <Button size="sm" variant="primary" onClick={() => void act("evaluate")} loading={busy === "evaluate"} disabled={!ckpt.predictions || evalJob?.status === "running"}>
            {s.evaluate.evaluate}
          </Button>
        </div>
        {predictJob ? <JobLine s={s} job={predictJob} onChange={refresh} /> : null}
        {evalJob ? <JobLine s={s} job={evalJob} onChange={refresh} /> : null}
        <ErrorNotice s={s} error={error} />
      </RuledSection>

      <RuledSection title={s.evaluate.metricsFor} actions={view?.threshold != null ? <span className="rl-muted rl-num">{s.evaluate.thresholdUsed(fixed(view.threshold, 2))}</span> : undefined}>
        {view ? <Results s={s} t={t} view={view} histogram={histogram} operating={operating} /> : <EmptyState title={ckpt.predictions ? s.evaluate.noMetrics : s.evaluate.needPredictions} dashed />}
      </RuledSection>
    </div>
  );
}

function Results({
  s,
  t,
  view,
  histogram,
  operating,
}: {
  s: TabProps["s"];
  t: TabProps["t"];
  view: MetricsView;
  histogram: ScoreHistogramData | null;
  operating: OperatingCurve | null;
}) {
  const p = view.policies;
  const [ref, width] = useWidth<HTMLDivElement>();
  const [histRef, histWidth] = useWidth<HTMLDivElement>();
  return (
    <div className="rl-stack">
      <p className="rl-muted">
        {view.split === "val" ? s.evaluate.valNote : s.evaluate.testNote}
        {view.thresholdFrom === "val" && view.maxAccDrop !== null
          ? `${s.lang === "zh" ? "" : " "}${s.evaluate.tunedNote(t, String(Number((view.maxAccDrop * 100).toFixed(1))), view.tuningFallback)}`
          : null}
      </p>
      <div className="rl-tiles">
        <StatTile
          label={s.evaluate.savings(t)}
          value={cny(view.savingsCny, 3)}
          detail={s.evaluate.savingsDetail(pct(view.savingsPercent === null ? null : view.savingsPercent / 100))}
          {...(view.savingsCny !== null && view.savingsCny > 0 ? { tone: "success" as const } : {})}
        />
        <StatTile
          label={s.evaluate.routedAcc}
          value={`${pct(p.routed?.accuracy)} (${signedPct(view.accuracyDelta)})`}
          detail={s.evaluate.routedAccDetail(t, pct(p.strong?.accuracy), pct(p.cheap?.accuracy))}
          {...(view.accuracyDelta !== null && view.accuracyDelta < 0 ? { tone: "attention" as const } : {})}
        />
        <StatTile label={s.evaluate.strongShare(t)} value={pct(view.strongShare)} />
        <StatTile label={s.evaluate.auc} value={fixed(view.auc, 3)} detail={s.evaluate.aucDetail(t)} />
      </div>
      <div className="rl-two">
        <div className="rl-cell">
          <h3 className="rl-h3">{s.evaluate.curve}</h3>
          <div ref={ref} className="rl-chart">
            {width > 0 ? (
              <CostCurve
                view={view}
                width={width}
                labels={s.evaluate.curveLabels(t)}
                captions={{ x: s.evaluate.curveCaptionX, y: s.evaluate.curveCaptionY, sweep: s.evaluate.sweep }}
                reference={operating?.reference ? { ...operating.reference, label: s.evaluate.referenceMark } : null}
              />
            ) : null}
          </div>
          {operating ? (
            <>
              <h3 className="rl-h3 rl-after-table">{s.evaluate.operatingTitle}</h3>
              <Table size="sm">
                <TableHead>
                  <TableHeaderCell>{s.evaluate.operatingCol.point}</TableHeaderCell>
                  <TableHeaderCell align="right">{s.evaluate.operatingCol.threshold}</TableHeaderCell>
                  <TableHeaderCell align="right">{s.evaluate.operatingCol.accuracy}</TableHeaderCell>
                  <TableHeaderCell align="right">{s.evaluate.operatingCol.savings(t)}</TableHeaderCell>
                </TableHead>
                <TableBody>
                  {operating.tuned ? (
                    <TableRow>
                      <TableCell>{s.evaluate.operatingTuned}</TableCell>
                      <TableCell numeric>{fixed(operating.tuned.threshold, 2)}</TableCell>
                      <TableCell numeric>{pct(operating.tuned.accuracy)}</TableCell>
                      <TableCell numeric>{pct(operating.tuned.savingsPercent / 100)}</TableCell>
                    </TableRow>
                  ) : null}
                  <TableRow>
                    <TableCell>{s.evaluate.operatingReference}</TableCell>
                    {operating.reference ? (
                      <>
                        <TableCell numeric>{fixed(operating.reference.threshold, 2)}</TableCell>
                        <TableCell numeric>{pct(operating.reference.accuracy)}</TableCell>
                        <TableCell numeric>{pct(operating.reference.savingsPercent / 100)}</TableCell>
                      </>
                    ) : (
                      <>
                        <TableCell numeric>{DASH}</TableCell>
                        <TableCell numeric>{DASH}</TableCell>
                        <TableCell numeric>{DASH}</TableCell>
                      </>
                    )}
                  </TableRow>
                </TableBody>
              </Table>
              {operating.reference ? null : <p className="rl-muted">{s.evaluate.operatingNever(t)}</p>}
            </>
          ) : null}
        </div>
        <div className="rl-cell rl-scroll-x">
          <Table size="sm">
            <TableHead>
              <TableHeaderCell>{s.evaluate.policyTable(t).policy}</TableHeaderCell>
              <TableHeaderCell align="right">{s.evaluate.policyTable(t).accuracy}</TableHeaderCell>
              <TableHeaderCell align="right">{s.evaluate.policyTable(t).cost}</TableHeaderCell>
              <TableHeaderCell align="right">{s.evaluate.policyTable(t).strongShare}</TableHeaderCell>
            </TableHead>
            <TableBody>
              {POLICIES.map((name) => (
                <TableRow key={name}>
                  <TableCell nowrap>{s.evaluate.policies(t)[name]}</TableCell>
                  <TableCell numeric>{pct(p[name]?.accuracy)}</TableCell>
                  <TableCell numeric>{cny(p[name]?.costCny, 3)}</TableCell>
                  <TableCell numeric>{p[name]?.strongShare != null ? pct(p[name]?.strongShare) : DASH}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {histogram ? (
            <>
              <h3 className="rl-h3 rl-after-table">{s.evaluate.histogram}</h3>
              <div ref={histRef} className="rl-chart">
                {histWidth > 0 ? (
                  <ScoreHistogram
                    histogram={histogram}
                    threshold={view.threshold}
                    width={histWidth}
                    caption={s.evaluate.histogramAxis}
                    rowLabel={s.evaluate.histogramRow}
                    binTitle={s.evaluate.histogramBin}
                  />
                ) : null}
              </div>
            </>
          ) : null}
        </div>
      </div>
      {view.sources.length > 0 ? (
        <>
          <h3 className="rl-h3">{s.evaluate.perSource}</h3>
          <div className="rl-scroll-x">
            <Table size="sm">
              <TableHead>
                <TableHeaderCell>{s.evaluate.col(t).source}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).n}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).routed}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).strong}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).cheap}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).share}</TableHeaderCell>
                <TableHeaderCell align="right">{s.evaluate.col(t).savings}</TableHeaderCell>
              </TableHead>
              <TableBody>
                {view.sources.map((row) => (
                  <TableRow key={row.source}>
                    <TableCell nowrap>{row.source}</TableCell>
                    <TableCell numeric>{int(row.n)}</TableCell>
                    <TableCell numeric>{pct(row.routedAccuracy)}</TableCell>
                    <TableCell numeric>{pct(row.strongAccuracy)}</TableCell>
                    <TableCell numeric>{pct(row.cheapAccuracy)}</TableCell>
                    <TableCell numeric>{pct(row.strongShare)}</TableCell>
                    <TableCell numeric>{pct(row.savingsPercent === null ? null : row.savingsPercent / 100)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </>
      ) : null}
    </div>
  );
}
