/**
 * 「RSI 自进化」 on a finished run: the button in the task's header, and the trajectory under it.
 *
 * The button asks first — the press is the consent for up to two training runs that start without
 * a checklist — then opens an RSI assist (../lib/rsi.ts). The panel shows the trajectory as it
 * grows: the baseline, then each round with its learning rate, the Agent's hypothesis (round 1) or
 * its decision from the round before (round 2), the round's progress and its best eval loss
 * against the baseline's — the numbers read from the runs, live from the task list — and at the
 * end the Agent's summary, the best run, and one click that draws the three runs' curves on one
 * chart. While the Agent works, one line says what it is doing, any command waiting for the
 * user's approval shows with Allow / Deny, and Stop ends it: no round starts after it, and the
 * round still training stops.
 */
import { useEffect, useState } from "react";
import { Button, ConfirmModal, GlyphIcon, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post } from "./api.js";
import { ApprovalCards } from "./approvals.js";
import { useAssist, WorkingDetail } from "./assist-panel.js";
import { loss, rate } from "./format.js";
import { taskPlace } from "./place.js";
import type { Place } from "./place.js";
import { RunProgress, RunStatusIcon } from "./run-progress.js";
import { loadSdk } from "./sdk.js";
import type { ChatModel } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, RsiEntry, RsiView, RunSummary } from "./types.js";

/** Whether `run` can start an RSI: finished, with its config and an eval loss to compare. */
export const rsiReady = (run: RunSummary) => run.status === "done" && run.files.config && run.bestEvalLoss !== null;

/** The run's latest RSI, starting a new one, and stopping it. */
export function useRsi(s: Strings, run: RunSummary, model: ChatModel | null, onStarted: () => void) {
  const [assistId, setAssistId] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const state = useAssist(assistId, () => onStarted());
  const running = state.result?.assist.status === "running";

  useEffect(() => {
    let live = true;
    setAssistId(null);
    get<{ assists: AssistView[] }>(`/assists?run=${encodeURIComponent(run.name)}&kind=rsi`).then(
      (r) => live && setAssistId(r.assists[0]?.id ?? null),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [run.name]);

  // A round started: the task list reads the runs again, so the new run's row and progress show.
  const rounds = state.result?.rsi?.entries.length ?? 0;
  useEffect(() => {
    if (rounds > 1) onStarted();
  }, [rounds]);

  const start = async () => {
    setAsking(true);
    setError(null);
    try {
      const { assist } = await post<{ assist: AssistView }>("/assists", { kind: "rsi", run: run.name, lang: s.lang, model: model ?? undefined });
      setAssistId(assist.id);
      setConfirming(false);
    } catch (e) {
      setError(e instanceof ApiFailure && e.code === "rsi_running" ? s.rsi.busy : s.actions.failed(e instanceof Error ? e.message : String(e)));
      setConfirming(false);
    } finally {
      setAsking(false);
    }
  };

  const stop = async () => {
    if (assistId === null) return;
    try {
      const res = await post<{ sessionId: string }>(`/assists/${encodeURIComponent(assistId)}/rsi/stop`);
      const sdk = await loadSdk();
      await sdk?.abortSession(res.sessionId).catch(() => false);
    } catch (e) {
      setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      state.refresh();
      onStarted();
    }
  };

  return { assistId, state, running, asking, confirming, setConfirming, error, start, stop };
}

export type Rsi = ReturnType<typeof useRsi>;

/** The header button, and the question it asks first. */
export function RsiButton({ s, run, rsi }: { s: Strings; run: RunSummary; rsi: Rsi }) {
  if (!rsiReady(run)) return null;
  return (
    <>
      <Button size="sm" variant="secondary" disabled={rsi.running} onClick={() => rsi.setConfirming(true)} leading={<GlyphIcon d={ICONS.sparkles} />}>
        {s.rsi.button}
      </Button>
      <ConfirmModal
        open={rsi.confirming}
        title={s.rsi.confirmTitle(run.name)}
        onClose={() => {
          if (!rsi.asking) rsi.setConfirming(false);
        }}
        onConfirm={() => void rsi.start()}
        confirmLabel={s.rsi.confirm}
        cancelLabel={s.actions.cancel}
        tone="primary"
        glyph={ICONS.sparkles}
        busy={rsi.asking}
      >
        <p className="lf-rsi-ask">{s.rsi.confirmTitle(run.name)}</p>
        <ul className="lf-rsi-terms">
          {s.rsi.confirmBody.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </ConfirmModal>
    </>
  );
}

const fmtLr = (lr: number | null) => (lr === null ? "—" : rate(lr));

/** An entry as the runs show it now: the task list's live summary when the run is there. */
function live(entry: RsiEntry, runs: RunSummary[]): { summary: RunSummary | null; bestEvalLoss: number | null } {
  const summary = runs.find((r) => r.name === entry.run) ?? null;
  return { summary, bestEvalLoss: summary?.bestEvalLoss ?? entry.bestEvalLoss };
}

function Delta({ value, base }: { value: number | null; base: number | null }) {
  if (value === null || base === null) return null;
  const d = value - base;
  if (Math.abs(d) < 5e-5) return <span className="lf-muted lf-num">±0</span>;
  return <span className={`lf-num ${d < 0 ? "lf-better" : "lf-worse"}`}>{`${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(4)}`}</span>;
}

function Entry({ s, entry, runs, base, best, go }: { s: Strings; entry: RsiEntry; runs: RunSummary[]; base: number | null; best: boolean; go: (place: Place) => void }) {
  const { summary, bestEvalLoss } = live(entry, runs);
  const label = entry.round === 0 ? s.rsi.baseline : s.rsi.round(entry.round);
  return (
    <li className="lf-rsi-step" data-best={best || undefined}>
      <div className="lf-rsi-head">
        <span className="lf-rsi-label">{label}</span>
        <button type="button" className="lf-link lf-mono" onClick={() => go(taskPlace(entry.run))}>
          {entry.run}
        </button>
        <span className="lf-muted lf-num">{s.rsi.lr(fmtLr(entry.lr))}</span>
        {summary !== null ? <RunStatusIcon s={s} run={summary} size="sm" /> : <span className="lf-muted">{s.rsi.missing}</span>}
        {summary !== null && (summary.status === "running" || summary.status === "queued") ? <RunProgress s={s} run={summary} /> : null}
        <span className="lf-grow" />
        {bestEvalLoss !== null ? (
          <span className="lf-rsi-result">
            <span className="lf-muted">{s.rsi.bestEval}</span> <span className="lf-num">{loss(bestEvalLoss)}</span>
            {entry.round > 0 ? <Delta value={bestEvalLoss} base={base} /> : null}
          </span>
        ) : null}
        {best ? (
          <span className="lf-rsi-best" data-tooltip={s.rsi.bestHint}>
            <GlyphIcon d={ICONS.trophy} />
            {s.rsi.best}
          </span>
        ) : null}
      </div>
      {entry.why !== null ? (
        <p className="lf-rsi-why">
          <span className="lf-rsi-why-label">{entry.round === 1 ? s.rsi.hypothesis : s.rsi.decision}</span>
          {entry.why}
        </p>
      ) : null}
    </li>
  );
}

/** The trajectory of the run's latest RSI, live while it works. */
export function RsiPanel({ s, rsi, runs, go, onCompare }: { s: Strings; rsi: Rsi; runs: RunSummary[]; go: (place: Place) => void; onCompare: (others: string[]) => void }) {
  const { state } = rsi;
  const result = state.result;
  const view: RsiView | null = result?.rsi ?? null;
  if (rsi.error !== null && view === null) {
    return (
      <Notice tone="danger" variant="inline">
        {rsi.error}
      </Notice>
    );
  }
  if (result === null || view === null) return null;
  const { assist } = result;
  const working = assist.status === "running";
  const base = view.entries[0] ? live(view.entries[0], runs).bestEvalLoss : null;
  // The best now, from the live numbers: the finished entry with the lowest best eval loss.
  let best: string | null = null;
  let low = Infinity;
  for (const e of view.entries) {
    const l = live(e, runs);
    const done = (l.summary?.status ?? e.status) === "done";
    if (done && l.bestEvalLoss !== null && l.bestEvalLoss < low) {
      low = l.bestEvalLoss;
      best = e.run;
    }
  }
  const pending = working && !view.stopped ? Math.max(0, view.maxRounds - (view.entries.length - 1)) : 0;
  const others = view.entries.slice(1).map((e) => e.run).filter((name) => runs.some((r) => r.name === name && r.files.trainerLog));
  const lastRound = view.entries.length > 1 ? view.entries[view.entries.length - 1]! : null;
  const roundLive = lastRound !== null && ["running", "queued"].includes(live(lastRound, runs).summary?.status ?? "");

  return (
    <section className="lf-rsi" aria-label={s.rsi.title}>
      <header className="lf-rsi-top">
        <span className="lf-summary-mark" aria-hidden="true">
          <GlyphIcon d={ICONS.sparkles} />
        </span>
        <h3 className="lf-h3">{s.rsi.title}</h3>
        <span className="lf-muted">{view.stopped ? s.rsi.stopped : working ? s.rsi.rounds(view.entries.length - 1, view.maxRounds) : assist.status === "failed" ? s.rsi.ended : s.rsi.finished}</span>
        <span className="lf-grow" />
        {working && !view.stopped ? (
          <Button size="sm" variant="ghost" onClick={() => void rsi.stop()} leading={<GlyphIcon d={ICONS.stopCircle} />}>
            {s.rsi.stop}
          </Button>
        ) : null}
      </header>
      {working ? (
        <div className="lf-assist-line" aria-live="polite">
          <Spinner size="sm" label={s.rsi.working} />
          <span>{roundLive ? s.rsi.waiting : s.rsi.working}</span>
          <WorkingDetail s={s} state={state} since={assist.createdAt} />
        </div>
      ) : null}
      {working ? <ApprovalCards s={s} approvals={state.approvals} /> : null}
      <ol className="lf-rsi-steps">
        {view.entries.map((e) => (
          <Entry key={e.run} s={s} entry={e} runs={runs} base={base} best={!working && e.run === best} go={go} />
        ))}
        {Array.from({ length: pending }, (_, i) => view.entries.length + i).map((round) => (
          <li key={`next-${round}`} className="lf-rsi-step lf-rsi-next">
            <div className="lf-rsi-head">
              <span className="lf-rsi-label">{s.rsi.round(round)}</span>
              <span className="lf-muted">{round === view.entries.length ? (roundLive ? s.rsi.afterRound(round - 1) : s.rsi.deciding(round)) : s.rsi.afterRound(round - 1)}</span>
            </div>
          </li>
        ))}
      </ol>
      {assist.status === "failed" && assist.error ? (
        <Notice tone="danger" variant="inline">
          {s.assist.failed(assist.error)}
        </Notice>
      ) : null}
      {view.conclusion !== null ? (
        <div className="lf-summary">
          <span className="lf-summary-mark" aria-hidden="true">
            <GlyphIcon d={ICONS.trophy} />
          </span>
          <div className="lf-summary-body">
            <p className="lf-summary-text">{view.conclusion.summary}</p>
          </div>
        </div>
      ) : null}
      {!working && view.conclusion === null && assist.status === "completed" ? <p className="lf-muted lf-note">{s.rsi.noConclusion}</p> : null}
      {others.length > 0 ? (
        <div>
          <Button size="sm" variant="secondary" onClick={() => onCompare(others)} leading={<GlyphIcon d={ICONS.barChart} />}>
            {s.rsi.compare(others.length + 1)}
          </Button>
        </div>
      ) : null}
      {rsi.error !== null ? (
        <Notice tone="danger" variant="inline">
          {rsi.error}
        </Notice>
      ) : null}
    </section>
  );
}
