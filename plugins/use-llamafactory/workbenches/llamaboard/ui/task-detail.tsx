/**
 * One task: a header with its status, progress and actions; the failure in plain words when it
 * failed; a finished run's 「RSI 自进化」 and the trajectory of its latest RSI (./rsi-view.tsx);
 * then its curves, config, results and log. Curves are there once the run has points: a run that
 * has none yet (starting, or failed before its first step) opens on its log.
 */
import type { ReactNode } from "react";
import { Button, EmptyState, GlyphIcon, ICONS, Tabs } from "@prismshadow/penguin-ui";
import { ConfigTab } from "./config-tab.js";
import { CurvesTab } from "./curves-tab.js";
import { FailureView } from "./failure-view.js";
import { ago, when } from "./format.js";
import { LogTab } from "./log-tab.js";
import { DETAIL_TABS } from "./place.js";
import type { Place } from "./place.js";
import { ResultsTab } from "./results-tab.js";
import { HeaderActions } from "./run-actions.js";
import type { RunActions } from "./run-actions.js";
import { RunProgress, RunStatusIcon } from "./run-progress.js";
import { RsiButton, RsiPanel, useRsi } from "./rsi-view.js";
import type { ChatModel } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { EnvReport, RunSummary } from "./types.js";

export function TaskDetail({
  s,
  runs,
  place,
  go,
  actions,
  model,
  env,
  home,
  onStarted,
}: {
  s: Strings;
  runs: RunSummary[];
  place: Extract<Place, { view: "task" }>;
  go: (place: Place) => void;
  actions: RunActions;
  model: ChatModel | null;
  env: EnvReport | null;
  home: string | null;
  /** A run started from a failure's fix or an RSI round: the task list reads the runs again. */
  onStarted: () => void;
}) {
  const run = runs.find((r) => r.name === place.run);
  const back = (
    <Button size="sm" variant="ghost" onClick={() => go({ view: "tasks", sel: place.run })} leading={<GlyphIcon d={ICONS.arrowLeft} />}>
      {s.detail.back}
    </Button>
  );
  if (run === undefined) {
    return (
      <div className="lf-stack">
        <div>{back}</div>
        <EmptyState title={s.detail.gone} dashed />
      </div>
    );
  }
  return <Task key={run.name} s={s} run={run} runs={runs} place={place} go={go} actions={actions} model={model} env={env} home={home} onStarted={onStarted} back={back} />;
}

function Task({
  s,
  run,
  runs,
  place,
  go,
  actions,
  model,
  env,
  home,
  onStarted,
  back,
}: {
  s: Strings;
  run: RunSummary;
  runs: RunSummary[];
  place: Extract<Place, { view: "task" }>;
  go: (place: Place) => void;
  actions: RunActions;
  model: ChatModel | null;
  env: EnvReport | null;
  home: string | null;
  onStarted: () => void;
  back: ReactNode;
}) {
  const rsi = useRsi(s, run, model, onStarted);
  const live = run.status === "running";
  const startedAt = run.startedAt ?? run.launch?.queuedAt ?? null;
  const facts = [
    run.model,
    [run.finetuningType, run.stage].filter(Boolean).join(" · ") || null,
    run.dataset,
    run.launch !== null && run.launch.gpus.length > 0 ? s.detail.gpus(run.launch.gpus.join(", ")) : null,
  ].filter((x): x is string => x !== null && x !== "");

  const tabs = DETAIL_TABS.filter((t) => t !== "curves" || run.files.trainerLog);
  const tab = place.tab !== null && tabs.includes(place.tab) ? place.tab : run.files.trainerLog ? "curves" : "log";
  let body: ReactNode;
  if (tab === "curves") {
    body = (
      <CurvesTab
        s={s}
        runs={runs}
        current={run.name}
        chosen={place.compare}
        setChosen={(compare) => go({ ...place, compare })}
        smoothing={place.smoothing}
        setSmoothing={(smoothing) => go({ ...place, smoothing })}
      />
    );
  } else if (tab === "config") body = <ConfigTab key={run.name} s={s} run={run.name} running={live} />;
  else if (tab === "results") body = <ResultsTab key={run.name} s={s} run={run.name} running={live} />;
  else body = <LogTab key={run.name} s={s} run={run.name} running={live} />;

  return (
    <div className="lf-stack">
      <div>{back}</div>
      <header className="lf-detail-head">
        <div className="lf-detail-title">
          <RunStatusIcon s={s} run={run} />
          <h2 className="lf-h2 lf-mono">{run.name}</h2>
          <span className="lf-muted">{s.status[run.status]}</span>
          <span className="lf-grow" />
          <RsiButton s={s} run={run} rsi={rsi} />
          <HeaderActions s={s} run={run} actions={actions} />
        </div>
        <div className="lf-detail-facts lf-muted">
          {facts.map((f, i) => (
            <span key={i}>{f}</span>
          ))}
          {startedAt !== null ? <span data-tooltip={when(startedAt, s.lang)}>{ago(startedAt, s.lang)}</span> : null}
        </div>
        {run.step !== null || run.status === "running" || run.status === "queued" ? <RunProgress s={s} run={run} wide /> : null}
      </header>
      {run.status === "failed" ? <FailureView s={s} run={run} runs={runs} env={env} home={home} go={go} model={model} onStarted={onStarted} /> : null}
      <RsiPanel s={s} rsi={rsi} runs={runs} go={go} onCompare={(others) => go({ ...place, tab: "curves", compare: [run.name, ...others] })} />
      <Tabs items={tabs.map((key) => ({ key, label: s.detail.tabs[key] }))} active={tab} onChange={(next) => go({ ...place, tab: next })} />
      <div>{body}</div>
    </div>
  );
}
