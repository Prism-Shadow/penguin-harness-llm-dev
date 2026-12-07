/**
 * A failed run's error in plain words, the error line under it, and 「让 AI 看看」: an AI assist
 * that reads the log and the config and answers with the cause and, when the fix is in the
 * config, a fixed config the user takes into Retrain with one click.
 */
import { useEffect, useState } from "react";
import { Button, GlyphIcon, ICONS, Notice } from "@prismshadow/penguin-ui";
import { get, post } from "./api.js";
import { AssistPanel, useAssist } from "./assist-panel.js";
import type { Place } from "./place.js";
import type { ChatModel } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, RunSummary } from "./types.js";

export function FailureView({ s, run, go, model }: { s: Strings; run: RunSummary; go: (place: Place) => void; model: ChatModel | null }) {
  const [assistId, setAssistId] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const state = useAssist(assistId);

  // The run's latest diagnosis, if one was asked for before.
  useEffect(() => {
    let live = true;
    get<{ assists: AssistView[] }>(`/assists?run=${encodeURIComponent(run.name)}&kind=diagnose`).then(
      (r) => live && setAssistId(r.assists[0]?.id ?? null),
      () => undefined,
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
  const running = state.result?.assist.status === "running";
  return (
    <div className="lf-failure">
      <Notice
        tone="danger"
        variant="callout"
        glyph={ICONS.xCircle}
        title={s.failure.kinds[kind]}
        action={running ? undefined : { label: s.failure.askAi, onClick: () => void ask(), busy: asking }}
      >
        {run.failure?.line ?? run.statusDetail ? <code className="lf-error-line">{run.failure?.line ?? run.statusDetail}</code> : null}
      </Notice>
      {error !== null ? (
        <Notice tone="danger" variant="inline">
          {error}
        </Notice>
      ) : null}
      {assistId !== null ? (
        <AssistPanel
          s={s}
          state={state}
          actions={(r) =>
            r.draft !== null ? (
              <Button variant="primary" size="sm" onClick={() => go({ view: "new", from: null, draft: r.assist.id })} leading={<GlyphIcon d={ICONS.rotateCcw} />}>
                {s.failure.applyFix}
              </Button>
            ) : (
              <span className="lf-muted">{s.failure.noDraft}</span>
            )
          }
        />
      ) : null}
    </div>
  );
}
