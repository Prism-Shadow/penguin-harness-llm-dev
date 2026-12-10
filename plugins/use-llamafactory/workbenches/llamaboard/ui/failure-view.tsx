/**
 * A failed run's error in plain words, the error line under it, and the AI's reading of it.
 *
 * Before any analysis, 「让 AI 看看」 is the one action: an AI assist reads the log and the config.
 * While it works, one line says so. Once it has answered: its summary (the cause in plain words,
 * then what it changed) and, when the fix is in the config, the fixed run as a checklist under it
 * (./checklist-card.tsx) — change any value, then 「确认并开始训练」 starts it, and the started
 * message links to its task. A quiet 「重新分析」 asks again.
 */
import { useEffect, useState } from "react";
import { Button, ICONS, Notice } from "@prismshadow/penguin-ui";
import { get, post } from "./api.js";
import { AssistPanel, AssistSummary, useAssist } from "./assist-panel.js";
import type { AssistResult } from "./assist-panel.js";
import { ChecklistCard } from "./checklist-card.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { failureText } from "./failure-text.js";
import { usePoll } from "./hooks.js";
import { openCard } from "./launch-state.js";
import type { CardState, CardValues } from "./launch-state.js";
import type { Place } from "./place.js";
import type { ChatModel } from "./sdk.js";
import { StartedLine } from "./started-line.js";
import type { Strings } from "./strings.js";
import type { AssistView, EnvReport, RunStarted, RunSummary } from "./types.js";

export function FailureView({
  s,
  run,
  runs,
  env,
  home,
  go,
  model,
  onStarted,
}: {
  s: Strings;
  run: RunSummary;
  runs: RunSummary[];
  env: EnvReport | null;
  home: string | null;
  go: (place: Place) => void;
  model: ChatModel | null;
  /** A run started from the fix: the task list reads the runs again. */
  onStarted: () => void;
}) {
  const [assistId, setAssistId] = useState<string | null>(null);
  const [looked, setLooked] = useState(false);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [card, setCard] = useState<CardState | null>(null);
  const state = useAssist(assistId);
  const [catalogLoaded, refreshCatalog] = usePoll(() => get<DatasetCatalog>("/datasets"), 0, [env?.builtinDatasets ?? null]);
  const catalog = catalogLoaded.state === "ready" ? catalogLoaded.value : null;
  const taken = new Set(runs.map((r) => r.name));
  const freeGpu = env === null || env.gpus.length === 0 ? null : (env.gpus.find((g) => g.run === null && !g.external) ?? env.gpus[0]!).index;

  // The run's latest analysis, if one was asked for before.
  useEffect(() => {
    let live = true;
    get<{ assists: AssistView[] }>(`/assists?run=${encodeURIComponent(run.name)}&kind=diagnose`).then(
      (r) => {
        if (!live) return;
        setAssistId(r.assists[0]?.id ?? null);
        setLooked(true);
      },
      () => live && setLooked(true),
    );
    return () => {
      live = false;
    };
  }, [run.name]);

  const ask = async () => {
    setAsking(true);
    setError(null);
    try {
      const { assist } = await post<{ assist: AssistView }>("/assists", { kind: "diagnose", run: run.name, lang: s.lang, model: model ?? undefined });
      setAssistId(assist.id);
      setCard(null);
    } catch (e) {
      setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setAsking(false);
    }
  };

  const confirm = (id: string) => async (values: CardValues) => {
    try {
      await post<RunStarted>(`/assists/${encodeURIComponent(id)}/confirm`, values);
      onStarted();
    } finally {
      state.refresh();
    }
  };

  const fix = (r: AssistResult) => {
    if (r.draft === null) return null;
    const id = r.assist.id;
    const live = r.started === null;
    const current = card !== null && card.key === id ? card : openCard(id, r.draft, freeGpu, r.asked);
    return (
      <>
        <ChecklistCard
          key={id}
          s={s}
          mode={live ? "live" : "started"}
          draft={r.draft}
          state={live ? current : undefined}
          onEdit={setCard}
          why={r.why}
          suggested={r.suggested}
          estimate={r.estimate}
          modelCached={r.modelCached}
          problems={r.problems}
          catalog={catalog}
          onCatalogChanged={refreshCatalog}
          gpus={env?.gpus ?? []}
          env={env}
          taken={taken}
          home={home}
          onConfirm={confirm(id)}
        />
        {r.started !== null ? <StartedLine s={s} run={r.started.run} link={r.started.link} go={go} /> : null}
      </>
    );
  };

  const kind = run.failure?.kind ?? "other";
  const line = run.failure?.line ?? run.statusDetail;
  const analysed = assistId !== null;
  return (
    <div className="lf-failure">
      <Notice
        tone="danger"
        variant="callout"
        glyph={ICONS.xCircle}
        title={failureText(s, kind, run.finetuningType)}
        action={looked && !analysed ? { label: s.failure.askAi, onClick: () => void ask(), busy: asking } : undefined}
      >
        {line ? <code className="lf-error-line">{line}</code> : null}
      </Notice>
      {error !== null ? (
        <Notice tone="danger" variant="inline">
          {error}
        </Notice>
      ) : null}
      {analysed ? (
        <AssistPanel
          s={s}
          state={state}
          working={s.assist.analyzing}
          done={(r) => (
            <AssistSummary text={r.summary ?? (r.draft !== null ? s.failure.fixReady : s.failure.noDraft)}>
              {fix(r)}
              <div className="lf-summary-actions">
                <Button variant="link" size="sm" loading={asking} onClick={() => void ask()}>
                  {s.assist.reanalyze}
                </Button>
              </div>
            </AssistSummary>
          )}
        />
      ) : null}
      {state.result?.assist.status === "failed" ? (
        <div>
          <Button variant="link" size="sm" loading={asking} onClick={() => void ask()}>
            {s.assist.reanalyze}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
