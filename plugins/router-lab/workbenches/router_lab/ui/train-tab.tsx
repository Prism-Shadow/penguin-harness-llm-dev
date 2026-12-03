/**
 * Train, after LlamaBoard's Train tab: grouped hyperparameters with their defaults (label
 * balancing among them, off by default) and an advanced fold, Preview command, Start and Abort,
 * then the live log beside the live loss curve, and the run's checkpoints.
 */
import { useEffect, useMemo, useState } from "react";
import {
  Badge,
  Button,
  CodeBlock,
  CollapsibleSection,
  EmptyState,
  Input,
  LineChart,
  Modal,
  RuledSection,
  Select,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "@prismshadow/penguin-ui";
import type { TabProps } from "./app.js";
import { ApiFailure, get, post } from "./api.js";
import { DASH, fixed, sci, since } from "./format.js";
import { usePoll, useWidth } from "./hooks.js";
import { ErrorNotice, JobLine, LiveLog, TONE } from "./job-line.js";
import type { Job } from "./types.js";

type Form = Record<
  | "learningRate"
  | "epochs"
  | "batchSize"
  | "gradAccum"
  | "cutoffLen"
  | "warmupRatio"
  | "scheduler"
  | "name"
  | "loraRank"
  | "loraAlpha"
  | "loraDropout"
  | "weightDecay"
  | "maxGradNorm"
  | "loggingSteps"
  | "seed"
  | "balanceRatio",
  string
> & { evalOnVal: boolean; balance: "none" | "oversample"; target: "strings" | "count" | "binary"; binaryCut: "1" | "2" };

/** The handler's defaults (lib/recipes.ts trainDefaults), shown as the starting values. */
function defaults(method: "full" | "lora"): Form {
  return {
    learningRate: method === "full" ? "1e-5" : "5e-5",
    epochs: method === "full" ? "3" : "5",
    batchSize: "2",
    gradAccum: "8",
    cutoffLen: "2048",
    warmupRatio: "0.1",
    scheduler: "cosine",
    name: "",
    loraRank: "64",
    loraAlpha: "128",
    loraDropout: "0.05",
    weightDecay: "0",
    maxGradNorm: "1",
    loggingSteps: "5",
    seed: "42",
    evalOnVal: true,
    balance: "none",
    balanceRatio: "1",
    target: "binary",
    binaryCut: "1",
  };
}

function body(method: "full" | "lora", form: Form): Record<string, unknown> {
  const out: Record<string, unknown> = { method, scheduler: form.scheduler, evalOnVal: form.evalOnVal };
  for (const key of ["learningRate", "epochs", "batchSize", "gradAccum", "cutoffLen", "warmupRatio", "weightDecay", "maxGradNorm", "loggingSteps", "seed"] as const)
    out[key] = Number(form[key]);
  if (method === "lora") for (const key of ["loraRank", "loraAlpha", "loraDropout"] as const) out[key] = Number(form[key]);
  if (form.name.trim() !== "") out.name = form.name.trim();
  if (form.balance === "oversample") Object.assign(out, { balance: "oversample", balanceRatio: Number(form.balanceRatio) });
  out.target = form.target;
  if (form.target === "binary") out.binaryCut = Number(form.binaryCut);
  return out;
}

export function TrainTab({ s, overview, selection, checkpoints, refresh }: TabProps) {
  const method = selection.method;
  const [form, setForm] = useState<Form>(() => defaults(method));
  useEffect(() => {
    // The method decides the learning rate's and the epochs' defaults; keep the rest of what was typed.
    setForm((f) => ({ ...f, learningRate: defaults(method).learningRate, epochs: defaults(method).epochs }));
  }, [method]);
  const [error, setError] = useState<{ message: string; next?: string } | null>(null);
  const [busy, setBusy] = useState<"preview" | "start" | null>(null);
  const [preview, setPreview] = useState<{ command: string; files: Record<string, string> } | null>(null);
  const run = overview.runs.find((r) => r.id === selection.run);

  const trainJobs = useMemo(() => overview.jobs.filter((j) => j.kind === "train" && j.run === run?.id), [overview.jobs, run?.id]);
  const latest: Job | undefined = trainJobs[trainJobs.length - 1];
  // The output follows the selected checkpoint's own training run; a run in progress comes first.
  const current: Job | undefined =
    latest?.status === "running" ? latest : (trainJobs.filter((j) => (j.args as { name?: string }).name === selection.checkpoint).at(-1) ?? latest);

  if (!run) return <EmptyState title={s.train.needRun} dashed />;
  if (!run.ready.dataset) return <EmptyState title={s.train.needDataset} dashed />;

  const set = (key: keyof Form) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const field = (key: Exclude<keyof Form, "evalOnVal" | "scheduler" | "balance" | "target" | "binaryCut">, label: string, numeric = true, disabled = false) => (
    <Input size="sm" label={label} value={form[key]} onChange={set(key)} inputMode={numeric ? "decimal" : undefined} spellCheck={false} disabled={disabled} />
  );

  const call = async (what: "preview" | "start") => {
    setBusy(what);
    setError(null);
    try {
      if (what === "preview") setPreview(await post(`/runs/${run.id}/steps/train/preview`, body(method, form)));
      else {
        await post(`/runs/${run.id}/steps/train`, body(method, form));
        refresh();
      }
    } catch (e) {
      setError(e instanceof ApiFailure ? { message: e.message, next: e.next } : { message: String(e) });
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="rl-stack">
      <RuledSection title={s.train.paramsTitle}>
        <div className="rl-grid rl-grid-5">
          <Input size="sm" label={s.train.method} value={s.methods[method]} readOnly />
          {field("learningRate", s.train.lr)}
          {field("epochs", s.train.epochs)}
          {field("batchSize", s.train.batch)}
          {field("gradAccum", s.train.accum)}
          {field("cutoffLen", s.train.cutoff)}
          {field("warmupRatio", s.train.warmup)}
          <Select size="sm" label={s.train.scheduler} value={form.scheduler} onChange={set("scheduler")}>
            <option value="cosine">cosine</option>
            <option value="linear">linear</option>
            <option value="constant_with_warmup">constant_with_warmup</option>
            <option value="cosine_with_restarts">cosine_with_restarts</option>
          </Select>
          <Input size="sm" label={s.train.template} value="qwen3_5 · enable_thinking: false" readOnly />
          <Input size="sm" label={s.train.name} value={form.name} placeholder={s.train.namePlaceholder} onChange={set("name")} spellCheck={false} />
          <Select size="sm" label={s.train.target} value={form.target} onChange={set("target")}>
            <option value="strings">{s.train.targets.strings}</option>
            <option value="count">{s.train.targets.count}</option>
            <option value="binary">{s.train.targets.binary}</option>
          </Select>
          {form.target === "binary" ? (
            <Select size="sm" label={s.train.binaryCut} value={form.binaryCut} onChange={set("binaryCut")}>
              <option value="1">{s.train.binaryCuts[1]}</option>
              <option value="2">{s.train.binaryCuts[2]}</option>
            </Select>
          ) : null}
          {method === "lora" ? field("loraRank", s.train.loraRank) : null}
          <Select size="sm" label={s.train.balance} value={form.balance} onChange={set("balance")}>
            <option value="none">{s.train.balanceNone}</option>
            <option value="oversample">{s.train.balanceOversample}</option>
          </Select>
          {field("balanceRatio", s.train.balanceRatio, true, form.balance === "none")}
        </div>
        <CollapsibleSection title={s.train.advanced} defaultOpen={false}>
          <div className="rl-grid rl-grid-5">
            {method === "lora" ? (
              <>
                {field("loraAlpha", s.train.loraAlpha)}
                {field("loraDropout", s.train.loraDropout)}
              </>
            ) : null}
            {field("weightDecay", s.train.weightDecay)}
            {field("maxGradNorm", s.train.gradNorm)}
            {field("loggingSteps", s.train.loggingSteps)}
            {field("seed", s.train.seed)}
            <label className="rl-switch">
              <Switch checked={form.evalOnVal} onChange={(v) => setForm((f) => ({ ...f, evalOnVal: v }))} aria-label={s.train.evalOnVal} />
              <span>{s.train.evalOnVal}</span>
            </label>
          </div>
        </CollapsibleSection>
        <div className="rl-actions">
          <Button size="sm" variant="secondary" onClick={() => void call("preview")} loading={busy === "preview"}>
            {s.train.preview}
          </Button>
          <Button size="sm" variant="primary" onClick={() => void call("start")} loading={busy === "start"} disabled={latest?.status === "running"}>
            {s.train.start}
          </Button>
        </div>
        <ErrorNotice s={s} error={error} />
      </RuledSection>

      <RuledSection title={s.train.output}>
        {current ? (
          <>
            <JobLine s={s} job={current} onChange={refresh} showLog={false} />
            <TrainOutput s={s} job={current} />
          </>
        ) : (
          <EmptyState title={s.train.lossEmpty} dashed />
        )}
      </RuledSection>

      <RuledSection title={s.train.checkpoints} count={checkpoints.length}>
        {checkpoints.length === 0 ? (
          <EmptyState title={s.train.checkpointsEmpty} dashed />
        ) : (
          <div className="rl-scroll-x">
            <Table size="sm">
              <TableHead>
                <TableHeaderCell>{s.train.col.name}</TableHeaderCell>
                <TableHeaderCell>{s.train.col.method}</TableHeaderCell>
                <TableHeaderCell align="right">{s.train.col.lr}</TableHeaderCell>
                <TableHeaderCell align="right">{s.train.col.epochs}</TableHeaderCell>
                <TableHeaderCell align="right">{s.train.col.loss}</TableHeaderCell>
                <TableHeaderCell>{s.train.col.status}</TableHeaderCell>
                <TableHeaderCell>{s.train.col.predicted}</TableHeaderCell>
                <TableHeaderCell>{s.train.col.evaluated}</TableHeaderCell>
              </TableHead>
              <TableBody>
                {checkpoints.map((c) => (
                  <TableRow key={c.name}>
                    <TableCell nowrap>{c.name}</TableCell>
                    <TableCell>{c.method ? s.methods[c.method] : DASH}</TableCell>
                    <TableCell numeric>{sci(c.args.learningRate)}</TableCell>
                    <TableCell numeric>{typeof c.args.epochs === "number" ? String(c.args.epochs) : DASH}</TableCell>
                    <TableCell numeric>{fixed(c.finalLoss, 4)}</TableCell>
                    <TableCell>{c.status === "unknown" ? DASH : <Badge tone={TONE[c.status]}>{s.status[c.status]}</Badge>}</TableCell>
                    <TableCell>{c.predictions ? s.train.yes : s.train.no}</TableCell>
                    <TableCell>{c.metrics.length > 0 ? s.train.yes : s.train.no}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </RuledSection>

      <Modal open={preview !== null} title={s.train.previewTitle} onClose={() => setPreview(null)} closeLabel={s.train.close}>
        {preview ? (
          <div className="rl-preview">
            <CodeBlock language="bash" code={preview.command} />
            {Object.entries(preview.files).map(([file, content]) => (
              <div key={file}>
                <div className="rl-muted rl-mono">{file}</div>
                <CodeBlock language="yaml" code={content} />
              </div>
            ))}
          </div>
        ) : null}
      </Modal>
    </div>
  );
}

function TrainOutput({ s, job }: { s: TabProps["s"]; job: Job }) {
  const running = job.status === "running";
  const [loss] = usePoll(
    () =>
      get<{
        points: { step: number; loss: number | null; evalLoss: number | null }[];
        percentage: number | null;
        remaining: string | null;
        checkpoints: Selected[];
        best: Selected | null;
      }>(`/jobs/${job.id}/loss`),
    running ? 3000 : 0,
    [job.id, job.status],
  );
  const [ref, width] = useWidth<HTMLDivElement>();
  // One category per logged step. The training and the validation loss are logged at different
  // steps, so each line is drawn through its own points, read between them where the other one
  // was logged (and left out before its first point and after its last).
  const all = loss.state === "ready" ? loss.value.points : [];
  const steps = [...new Set(all.filter((p) => p.loss !== null || p.evalLoss !== null).map((p) => p.step))].sort((a, b) => a - b);
  const at = (step: number, key: "loss" | "evalLoss"): number | null => {
    const own = all.filter((p) => p[key] !== null).map((p) => [p.step, p[key] as number] as const);
    const exact = own.find(([x]) => x === step);
    if (exact) return exact[1];
    const before = [...own].reverse().find(([x]) => x < step);
    const after = own.find(([x]) => x > step);
    if (!before || !after) return null;
    return before[1] + ((after[1] - before[1]) * (step - before[0])) / (after[0] - before[0]);
  };
  const points = all.filter((p) => p.loss !== null);
  const hasEval = all.some((p) => p.evalLoss !== null);
  // The checkpoint kept is the one with the best validation AUC: a lone point on that step.
  const best = loss.state === "ready" ? loss.value.best : null;
  const bestAt = best !== null && steps.includes(best.step) ? best : null;
  const scored = loss.state === "ready" ? loss.value.checkpoints : [];
  return (
    <div className="rl-two">
      <div className="rl-cell">
        <h3 className="rl-h3">{s.train.log}</h3>
        <LiveLog jobId={job.id} running={running} label={s.train.log} />
      </div>
      <div className="rl-cell">
        <h3 className="rl-h3">
          {s.train.loss}
          {typeof (job.args as { name?: unknown }).name === "string" ? <span className="rl-muted"> · {(job.args as { name: string }).name}</span> : null}
          {running && loss.state === "ready" && loss.value.percentage !== null ? (
            <span className="rl-muted rl-num">
              {" "}
              · {loss.value.percentage.toFixed(0)}%{loss.value.remaining ? ` · ${loss.value.remaining}` : ""}
            </span>
          ) : null}
          <span className="rl-muted rl-num"> · {since(job.startedAt, job.endedAt)}</span>
          {bestAt ? <span className="rl-muted rl-num"> · {s.train.bestStep(bestAt.step)}</span> : null}
        </h3>
        <div ref={ref} className="rl-chart">
          {points.length > 1 && width > 0 ? (
            <LineChart
              width={width}
              height={220}
              categories={steps.map(String)}
              series={[
                { label: s.train.loss, values: steps.map((step) => at(step, "loss")) },
                ...(hasEval ? [{ label: s.train.evalLoss, values: steps.map((step) => at(step, "evalLoss")) }] : []),
                ...(bestAt
                  ? [{ label: s.train.bestCheckpoint(bestAt.step), values: steps.map((step) => (step === bestAt.step ? (bestAt.evalLoss ?? at(step, "evalLoss")) : null)) }]
                  : []),
              ]}
              fmtValue={(v) => v.toFixed(3)}
              label={s.train.loss}
              captions={{ x: s.train.step }}
              legend={hasEval}
            />
          ) : (
            <EmptyState title={s.train.lossEmpty} dashed />
          )}
        </div>
        {scored.length > 0 ? (
          <>
            <h3 className="rl-h3 rl-after-table">{s.train.selectionTitle}</h3>
            <Table size="sm">
              <TableHead>
                <TableHeaderCell align="right">{s.train.selectionCol.step}</TableHeaderCell>
                <TableHeaderCell align="right">{s.train.selectionCol.auc}</TableHeaderCell>
                <TableHeaderCell align="right">{s.train.selectionCol.loss}</TableHeaderCell>
                <TableHeaderCell>{s.train.selectionCol.kept}</TableHeaderCell>
              </TableHead>
              <TableBody>
                {scored.map((c) => (
                  <TableRow key={c.step}>
                    <TableCell numeric>{c.step}</TableCell>
                    <TableCell numeric>{fixed(c.valAuc, 3)}</TableCell>
                    <TableCell numeric>{fixed(c.evalLoss, 3)}</TableCell>
                    <TableCell>{best?.step === c.step ? <Badge tone="success">{s.train.kept}</Badge> : null}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </>
        ) : null}
      </div>
    </div>
  );
}

/** A half-epoch checkpoint scored on validation after training (lib/jobs.ts SelectedCheckpoint). */
interface Selected {
  step: number;
  valAuc: number | null;
  evalLoss: number | null;
}
