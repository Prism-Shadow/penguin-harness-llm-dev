/**
 * Runs: every LlamaFactory output_dir under the runs folder, newest first, with what LlamaBoard
 * shows of a run at a glance — model, stage and method, status, step, the latest loss and the
 * best eval loss. Choosing a row opens its curves.
 */
import { Badge, CopyButton, EmptyState, Table, TableBody, TableCell, TableHead, TableHeaderCell, TableRow } from "@prismshadow/penguin-ui";
import { ago, DASH, fixed, progress, when } from "./format.js";
import type { Strings } from "./strings.js";
import type { RunStatus, RunSummary } from "./types.js";

export const TONE: Record<RunStatus, "success" | "done" | "danger" | "neutral"> = {
  running: "success",
  done: "done",
  failed: "danger",
  stopped: "neutral",
};

export function StatusBadge({ s, run }: { s: Strings; run: RunSummary }) {
  return (
    <Badge tone={TONE[run.status]} tooltip={run.statusDetail ?? undefined}>
      {s.status[run.status]}
    </Badge>
  );
}

export function RunsRoot({ s, runsRoot }: { s: Strings; runsRoot: string }) {
  return (
    <div className="lf-root">
      <span className="lf-muted">{s.app.runsRoot}</span>
      <code className="lf-mono lf-root-path" title={runsRoot}>
        {runsRoot}
      </code>
      <CopyButton text={runsRoot} label={s.app.copyPath} size="sm" />
    </div>
  );
}

export function RunsTab({
  s,
  runs,
  runsRoot,
  onOpen,
}: {
  s: Strings;
  runs: RunSummary[];
  runsRoot: string;
  onOpen: (run: string) => void;
}) {
  if (runs.length === 0)
    return (
      <div className="lf-stack">
        <EmptyState
          title={s.empty.title}
          description={
            <>
              <span className="lf-block">{s.empty.description}</span>
              <span className="lf-block lf-example">{s.empty.example}</span>
            </>
          }
          dashed
        />
        <RunsRoot s={s} runsRoot={runsRoot} />
      </div>
    );
  return (
    <div className="lf-stack">
      <div className="lf-scroll-x">
        <Table size="sm">
          <TableHead>
            <TableHeaderCell>{s.runs.name}</TableHeaderCell>
            <TableHeaderCell>{s.runs.model}</TableHeaderCell>
            <TableHeaderCell>{s.runs.stage}</TableHeaderCell>
            <TableHeaderCell>{s.runs.method}</TableHeaderCell>
            <TableHeaderCell>{s.runs.status}</TableHeaderCell>
            <TableHeaderCell align="right">{s.runs.progress}</TableHeaderCell>
            <TableHeaderCell align="right">{s.runs.loss}</TableHeaderCell>
            <TableHeaderCell align="right">{s.runs.bestEval}</TableHeaderCell>
            <TableHeaderCell align="right">{s.runs.updated}</TableHeaderCell>
          </TableHead>
          <TableBody>
            {runs.map((run) => (
              <TableRow key={run.name}>
                <TableCell nowrap>
                  <button type="button" className="lf-link" onClick={() => onOpen(run.name)} aria-label={s.runs.open(run.name)}>
                    {run.name}
                  </button>
                </TableCell>
                <TableCell>
                  <span className="lf-clip" title={run.model ?? undefined}>
                    {run.model ?? DASH}
                  </span>
                </TableCell>
                <TableCell>{run.stage ?? DASH}</TableCell>
                <TableCell>{run.finetuningType ?? DASH}</TableCell>
                <TableCell nowrap>
                  <StatusBadge s={s} run={run} />
                </TableCell>
                <TableCell numeric nowrap>
                  {progress(run.step, run.totalSteps)}
                </TableCell>
                <TableCell numeric>{fixed(run.latestLoss)}</TableCell>
                <TableCell numeric>{fixed(run.bestEvalLoss)}</TableCell>
                <TableCell numeric nowrap>
                  <span title={when(run.updatedAt, s.lang)}>{ago(run.updatedAt, s.lang)}</span>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      <RunsRoot s={s} runsRoot={runsRoot} />
    </div>
  );
}
