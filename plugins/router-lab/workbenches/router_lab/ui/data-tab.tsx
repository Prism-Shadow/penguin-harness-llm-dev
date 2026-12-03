/**
 * Data: start from the bundled dataset, or build a new one — Collect, Answer (pilot, then
 * full) and Label, each a job with live progress and spend against the budget — then the
 * dataset's split sizes, label histogram, per-source table and the gates that say whether its
 * labels carry a routing signal.
 */
import { useState } from "react";
import {
  BarChart,
  Button,
  ChoiceGroup,
  EmptyState,
  Input,
  Notice,
  RuledSection,
  StatTile,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
  Textarea,
} from "@prismshadow/penguin-ui";
import type { TabProps } from "./app.js";
import { ApiFailure, get, post } from "./api.js";
import { cny, int, pct } from "./format.js";
import { useWidth, usePoll } from "./hooks.js";
import { ErrorNotice, JobLine } from "./job-line.js";
import type { DatasetStats, Job, Run } from "./types.js";

type StepKey = "collect" | "pilot" | "full" | "label";

function latestJob(jobs: readonly Job[], run: string, kind: Job["kind"], mode?: "pilot" | "full"): Job | undefined {
  return [...jobs].reverse().find((j) => j.run === run && j.kind === kind && (mode === undefined || (j.args as { mode?: string }).mode === mode));
}

export function DataTab({ s, t, overview, selection, select, refresh }: TabProps) {
  const run: Run | undefined = overview.runs.find((r) => r.id === selection.run);
  const [mode, setMode] = useState<"bundled" | "new">(run?.source === "new" ? "new" : "bundled");
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [form, setForm] = useState({ id: "", size: "1500", seed: "0", mix: "" });

  const act = async (key: string, fn: () => Promise<unknown>) => {
    setBusy(key);
    setError(null);
    try {
      await fn();
      refresh();
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setBusy(null);
    }
  };

  const useBundled = () =>
    act("bundled", async () => {
      const body = await post<{ run: Run }>("/runs", { from: "bundled" });
      select({ run: body.run.id, checkpoint: null });
    });

  const createNew = () =>
    act("create", async () => {
      let mix: unknown;
      if (form.mix.trim() !== "") mix = JSON.parse(form.mix);
      const body = await post<{ run: Run }>("/runs", {
        from: "new",
        ...(form.id.trim() !== "" ? { id: form.id.trim() } : {}),
        size: Number(form.size),
        seed: Number(form.seed),
        ...(mix !== undefined ? { mix } : {}),
      });
      select({ run: body.run.id, checkpoint: null });
    });

  const startStep = (key: StepKey) =>
    act(key, async () => {
      if (!run) return;
      if (key === "collect") await post(`/runs/${run.id}/steps/collect`, {});
      if (key === "pilot") await post(`/runs/${run.id}/steps/answer`, { mode: "pilot" });
      if (key === "full") await post(`/runs/${run.id}/steps/answer`, { mode: "full" });
      if (key === "label") await post(`/runs/${run.id}/steps/label`, {});
    });

  const runningAny = (kind: Job["kind"]) => overview.jobs.some((j) => j.run === run?.id && j.kind === kind && j.status === "running");
  const steps: { key: StepKey; label: string; job: Job | undefined; enabled: boolean }[] = run
    ? [
        { key: "collect", label: s.data.collect, job: latestJob(overview.jobs, run.id, "collect"), enabled: !runningAny("collect") },
        { key: "pilot", label: s.data.pilot, job: latestJob(overview.jobs, run.id, "answer", "pilot"), enabled: run.ready.candidates && !runningAny("answer") },
        { key: "full", label: s.data.full, job: latestJob(overview.jobs, run.id, "answer", "full"), enabled: run.ready.candidates && !runningAny("answer") },
        { key: "label", label: s.data.label, job: latestJob(overview.jobs, run.id, "label"), enabled: run.ready.answers && !runningAny("label") },
      ]
    : [];

  return (
    <div className="rl-stack">
      <RuledSection title={s.data.sourceTitle}>
        <ChoiceGroup
          shape="card"
          aria-label={s.data.sourceTitle}
          value={mode}
          onChange={(v) => setMode(v === "new" ? "new" : "bundled")}
          options={[
            { value: "bundled", label: s.data.bundled, description: s.data.bundledDesc },
            { value: "new", label: s.data.build, description: s.data.buildDesc(t) },
          ]}
        />
        {mode === "bundled" ? (
          <div className="rl-actions">
            <Button variant="primary" size="sm" onClick={() => void useBundled()} loading={busy === "bundled"}>
              {s.data.useBundled}
            </Button>
          </div>
        ) : (
          <div className="rl-form">
            <div className="rl-grid rl-grid-4">
              <Input size="sm" label={s.data.runId} value={form.id} placeholder="run-1" onChange={(e) => setForm({ ...form, id: e.target.value })} spellCheck={false} />
              <Input size="sm" label={s.data.size} value={form.size} inputMode="numeric" onChange={(e) => setForm({ ...form, size: e.target.value })} />
              <Input size="sm" label={s.data.seed} value={form.seed} inputMode="numeric" onChange={(e) => setForm({ ...form, seed: e.target.value })} />
              <Input size="sm" label={s.data.budget} value={String(overview.settings.labelBudgetCny)} readOnly />
            </div>
            <Textarea size="sm" mono label={s.data.mix} hint={s.data.mixHint} rows={2} value={form.mix} onChange={(e) => setForm({ ...form, mix: e.target.value })} spellCheck={false} />
            <div className="rl-actions">
              <Button variant="primary" size="sm" onClick={() => void createNew()} loading={busy === "create"}>
                {s.data.createRun}
              </Button>
            </div>
          </div>
        )}
        <ErrorNotice s={s} error={error} />
      </RuledSection>

      {run && run.source === "new" ? (
        <RuledSection title={s.data.stepsTitle}>
          <div className="rl-steps">
            {steps.map((step) => (
              <div key={step.key} className="rl-step">
                <Button size="sm" variant="secondary" disabled={!step.enabled} loading={busy === step.key} onClick={() => void startStep(step.key)}>
                  {step.label}
                </Button>
                {step.job ? (
                  <JobLine s={s} job={step.job} onChange={refresh} showKind={false} {...(step.job.kind === "answer" ? { budgetCny: overview.settings.labelBudgetCny } : {})} />
                ) : (
                  <span className="rl-muted">{s.data.stepIdle}</span>
                )}
              </div>
            ))}
          </div>
        </RuledSection>
      ) : null}

      {run ? <Stats s={s} t={t} run={run} budget={overview.settings.labelBudgetCny} jobs={overview.jobs} /> : null}
    </div>
  );
}

const LABELS = ["0", "0.33", "0.67", "1"];

function Stats({ s, t, run, budget, jobs }: { s: TabProps["s"]; t: TabProps["t"]; run: Run; budget: number; jobs: Job[] }) {
  // Refresh when a label job settles: its id is part of the key.
  const labelKey = [...jobs].reverse().find((j) => j.run === run.id && j.kind === "label")?.status ?? "";
  const [stats] = usePoll(
    () => get<{ stats: DatasetStats | null }>(`/runs/${run.id}`).then((b) => b.stats),
    0,
    [run.id, labelKey, run.counts.labeled],
  );
  const [chartRef, width] = useWidth<HTMLDivElement>();
  if (stats.state !== "ready" || stats.value === null)
    return (
      <RuledSection title={s.data.statsTitle}>
        <EmptyState title={s.data.statsEmpty} dashed />
      </RuledSection>
    );
  const st = stats.value;
  return (
    <RuledSection title={s.data.statsTitle}>
      <div className="rl-tiles">
        <StatTile label={s.data.train} value={int(st.splits.train)} />
        <StatTile label={s.data.val} value={int(st.splits.val)} />
        <StatTile label={s.data.test} value={int(st.splits.test)} />
        <StatTile label={s.data.excluded} value={int(st.splits.excluded)} {...(st.splits.unanswered > 0 ? { detail: s.data.unanswered(int(st.splits.unanswered)) } : {})} />
        <StatTile label={s.data.spend} value={cny(st.spentCny)} detail={s.data.spendOf(cny(budget, 0))} {...(st.spentCny !== null && st.spentCny > budget ? { tone: "danger" as const } : {})} />
      </div>
      <Notice tone={st.gates.ok ? "success" : "attention"} variant="inline" title={st.gates.ok ? s.data.gateOk : s.data.gateFail}>
        {s.data.gateDetail(t, pct(st.gates.cheapMissStrongHit), pct(st.gates.cheapAlwaysRight))}
      </Notice>
      <div className="rl-stack">
        <div className="rl-cell rl-half">
          <h3 className="rl-h3">{s.data.histogram}</h3>
          <div ref={chartRef} className="rl-chart">
            {width > 0 ? (
              <BarChart
                width={width}
                height={180}
                categories={LABELS}
                series={[
                  { label: s.data.trainVal, values: st.histogram.trainVal },
                  { label: s.data.test, values: st.histogram.test },
                ]}
                fmtValue={(v) => String(Math.round(v))}
                label={s.data.histogram}
                legend
              />
            ) : null}
          </div>
        </div>
        <div className="rl-cell rl-scroll-x">
          <Table size="sm">
            <TableHead>
              <TableHeaderCell>{s.data.sourceTable(t).source}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).n}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).cheap}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).cheap3}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).strong}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).labels}</TableHeaderCell>
              <TableHeaderCell align="right">{s.data.sourceTable(t).spend}</TableHeaderCell>
            </TableHead>
            <TableBody>
              {st.sources.map((row) => (
                <TableRow key={row.source}>
                  <TableCell nowrap>{row.source}</TableCell>
                  <TableCell numeric>{int(row.n)}</TableCell>
                  <TableCell numeric>{pct(row.cheapFirst)}</TableCell>
                  <TableCell numeric>{pct(row.cheap3of3, 0)}</TableCell>
                  <TableCell numeric>{pct(row.strong)}</TableCell>
                  <TableCell numeric nowrap>
                    {row.labels.map((share) => pct(share, 0)).join(" / ")}
                  </TableCell>
                  <TableCell numeric>{cny(row.spendCny)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </div>
    </RuledSection>
  );
}
