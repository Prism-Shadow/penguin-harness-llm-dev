/**
 * A failed run's error in plain words, the error line under it, and the AI's reading of it.
 *
 * Before any analysis, 「让 AI 看看」 is the one action: an AI assist reads the log and the config.
 * While it works, one line says so. Once it has answered: its summary (the cause in plain words,
 * then what it changed), 「用修正后的配置重新训练」 when the fix is in the config — taken into Retrain
 * with one click — and a quiet 「重新分析」 to ask again.
 */
import { useEffect, useState } from "react";
import { Button, GlyphIcon, ICONS, Notice } from "@prismshadow/penguin-ui";
import { get, post } from "./api.js";
import { AssistPanel, AssistSummary, useAssist } from "./assist-panel.js";
import type { Place } from "./place.js";
import type { ChatModel } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, RunSummary } from "./types.js";

export function FailureView({ s, run, go, model }: { s: Strings; run: RunSummary; go: (place: Place) => void; model: ChatModel | null }) {
  const [assistId, setAssistId] = useState<string | null>(null);
  const [looked, setLooked] = useState(false);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const state = useAssist(assistId);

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
    } catch (e) {
      setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setAsking(false);
    }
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
        title={s.failure.kinds[kind]}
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
              <div className="lf-summary-actions">
                {r.draft !== null ? (
                  <Button variant="primary" size="sm" onClick={() => go({ view: "new", from: null, draft: r.assist.id })} leading={<GlyphIcon d={ICONS.rotateCcw} />}>
                    {s.failure.applyFix}
                  </Button>
                ) : null}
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
