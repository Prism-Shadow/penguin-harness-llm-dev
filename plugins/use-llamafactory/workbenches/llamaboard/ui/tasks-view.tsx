/**
 * The task list: every run under the runs root, newest first — the ones started here and the
 * ones the Agent started from its shell — one line each with its status, progress, latest loss
 * and start time, and Stop / Retrain / Delete. A row opens the task; a run just started is picked
 * out. The list polls while the page is visible (app.tsx).
 */
import { useEffect, useRef } from "react";
import { Button, EmptyState, GlyphIcon, ICONS, Table, TableBody, TableCell, TableHead, TableHeaderCell, TableRow } from "@prismshadow/penguin-ui";
import { ago, DASH, loss, when } from "./format.js";
import type { Place } from "./place.js";
import { RowActions } from "./run-actions.js";
import type { RunActions } from "./run-actions.js";
import { RunProgress, RunStatusIcon } from "./run-progress.js";
import type { Strings } from "./strings.js";
import type { RunSummary } from "./types.js";

export function TasksView({
  s,
  runs,
  sel,
  go,
  actions,
}: {
  s: Strings;
  runs: RunSummary[];
  sel: string | null;
  go: (place: Place) => void;
  actions: RunActions;
}) {
  const picked = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    picked.current?.scrollIntoView({ block: "nearest" });
  }, [sel]);

  if (runs.length === 0) {
    return (
      <EmptyState
        title={s.tasks.emptyTitle}
        description={s.tasks.emptyBody}
        action={
          <Button variant="primary" onClick={() => go({ view: "new", from: null, draft: null })} leading={<GlyphIcon d={ICONS.plus} />}>
            {s.tasks.newRun}
          </Button>
        }
        dashed
      />
    );
  }
  // No tab named: the task opens on its curves once it has points, else on its log.
  const open = (run: string) => go({ view: "task", run, tab: null, compare: [], smoothing: 0.6 });
  return (
    <div className="lf-stack">
      <div className="lf-toolbar">
        <span className="lf-muted">{s.tasks.count(runs.length)}</span>
        <Button variant="primary" onClick={() => go({ view: "new", from: null, draft: null })} leading={<GlyphIcon d={ICONS.plus} />}>
          {s.tasks.newRun}
        </Button>
      </div>
      <div className="lf-scroll-x">
        <Table size="sm" framed={false}>
          <TableHead>
            <TableHeaderCell>
              <span className="lf-sr">{s.tasks.status}</span>
            </TableHeaderCell>
            <TableHeaderCell>{s.tasks.name}</TableHeaderCell>
            <TableHeaderCell className="lf-col-model">{s.tasks.model}</TableHeaderCell>
            <TableHeaderCell className="lf-col-method">{s.tasks.method}</TableHeaderCell>
            <TableHeaderCell className="lf-col-dataset">{s.tasks.dataset}</TableHeaderCell>
            <TableHeaderCell>{s.tasks.progress}</TableHeaderCell>
            <TableHeaderCell align="right">{s.tasks.loss}</TableHeaderCell>
            <TableHeaderCell align="right" className="lf-col-started">
              {s.tasks.started}
            </TableHeaderCell>
            <TableHeaderCell align="right">
              <span className="lf-sr">{s.tasks.actions}</span>
            </TableHeaderCell>
          </TableHead>
          <TableBody>
            {runs.map((run) => {
              const startedAt = run.startedAt ?? run.launch?.queuedAt ?? null;
              return (
                <TableRow
                  key={run.name}
                  className={run.name === sel ? "lf-row lf-row-sel" : "lf-row"}
                  onClick={() => open(run.name)}
                >
                  <TableCell nowrap>
                    <RunStatusIcon s={s} run={run} />
                  </TableCell>
                  <TableCell nowrap>
                    <button
                      ref={run.name === sel ? picked : undefined}
                      type="button"
                      className="lf-link"
                      aria-label={s.tasks.open(run.name)}
                      onClick={(e) => {
                        e.stopPropagation();
                        open(run.name);
                      }}
                    >
                      {run.name}
                    </button>
                    {run.launch?.origin === "agent" || run.launch === null ? (
                      <span className="lf-agent-mark" data-tooltip={s.tasks.byAgent}>
                        <GlyphIcon d={ICONS.robot} />
                      </span>
                    ) : null}
                  </TableCell>
                  <TableCell className="lf-col-model">
                    <span className="lf-clip" data-tooltip={run.model ?? undefined}>
                      {run.model?.split("/").pop() ?? DASH}
                    </span>
                  </TableCell>
                  <TableCell nowrap className="lf-col-method">
                    {[run.finetuningType, run.stage].filter(Boolean).join(" · ") || DASH}
                  </TableCell>
                  <TableCell className="lf-col-dataset">
                    <span className="lf-clip" data-tooltip={run.dataset ?? undefined}>
                      {run.dataset ?? DASH}
                    </span>
                  </TableCell>
                  <TableCell>
                    <RunProgress s={s} run={run} />
                  </TableCell>
                  <TableCell numeric>{loss(run.latestLoss)}</TableCell>
                  <TableCell numeric nowrap className="lf-col-started">
                    <span data-tooltip={when(startedAt, s.lang)}>{ago(startedAt, s.lang)}</span>
                  </TableCell>
                  <TableCell align="right" nowrap>
                    <RowActions s={s} run={run} actions={actions} />
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </div>
    </div>
  );
}
