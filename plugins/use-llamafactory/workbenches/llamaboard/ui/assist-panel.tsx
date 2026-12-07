/**
 * One AI assist on screen: the answer as the Agent writes it and what it is doing, followed live
 * over the page SDK (one reader, for the assist shown, closed when it ends or the page hides),
 * with a Stop button; the saved answer once it ends. The handler stays the record: the page polls
 * it while the assist runs and re-reads it on the Session's `task_end`.
 */
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { AssistantText, Button, GlyphIcon, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import { get } from "./api.js";
import { usePoll } from "./hooks.js";
import { loadSdk } from "./sdk.js";
import type { SessionReader } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, LaunchDraft, Problem } from "./types.js";

export interface AssistResult {
  assist: AssistView;
  draft: LaunchDraft | null;
  problems: Problem[];
}

type ToolKind = "command" | "read" | "write" | "search" | "other";

function toolKind(name: string): ToolKind {
  if (/exec|shell|bash|command|terminal/i.test(name)) return "command";
  if (/read|view|list|glob|grep|cat/i.test(name)) return "read";
  if (/write|edit|patch|create/i.test(name)) return "write";
  if (/search|fetch|web/i.test(name)) return "search";
  return "other";
}

/** Follows assist `id`: its saved state, its live text and activity while it runs. */
export function useAssist(id: string | null, onSettled?: (result: AssistResult) => void) {
  // Poll while the assist runs; once it has ended its saved state no longer changes.
  const [pollMs, setPollMs] = useState(3000);
  const [loaded, refresh] = usePoll(
    () => (id === null ? Promise.resolve(null) : get<AssistResult>(`/assists/${encodeURIComponent(id)}`)),
    id === null ? 0 : pollMs,
    [id],
  );
  const result = loaded.state === "ready" ? loaded.value : null;
  const running = result?.assist.status === "running";
  const ended = result !== null && !running;
  useEffect(() => setPollMs(ended ? 0 : 3000), [ended]);
  const sessionId = result?.assist.sessionId ?? null;
  const [live, setLive] = useState("");
  const [activity, setActivity] = useState<ToolKind | "thinking" | null>(null);
  const reader = useRef<SessionReader | null>(null);
  const settledFor = useRef<string | null>(null);
  const onSettledRef = useRef(onSettled);
  onSettledRef.current = onSettled;

  // Follow the Session while it runs and the page is visible.
  useEffect(() => {
    if (!running || sessionId === null) return;
    let closed = false;
    const open = async () => {
      const sdk = await loadSdk();
      if (sdk === null || closed || document.hidden) return;
      let draft = "";
      const r = sdk.followSession(sessionId, { tailLimit: 1 });
      reader.current = r;
      r.on("event", ({ record }) => {
        if (record.origin !== undefined && record.origin !== null) return;
        const p = record.payload;
        if (p.type === "request_begin") {
          draft = "";
          setLive("");
          setActivity("thinking");
        } else if (p.type === "partial_text" && typeof p.text === "string") {
          draft += p.text;
          setLive(draft);
          setActivity(null);
        } else if (p.type === "tool_call") {
          setActivity(toolKind(typeof p.name === "string" ? p.name : ""));
        } else if (p.type === "task_end") {
          refresh();
        }
      });
      r.on("reset", () => {
        draft = "";
        setLive("");
      });
    };
    const close = () => {
      reader.current?.close();
      reader.current = null;
    };
    const onVisibility = () => {
      if (document.hidden) close();
      else if (reader.current === null) void open();
    };
    void open();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      closed = true;
      document.removeEventListener("visibilitychange", onVisibility);
      close();
    };
  }, [running, sessionId, refresh]);

  useEffect(() => {
    if (result === null || result.assist.status === "running" || settledFor.current === result.assist.id) return;
    settledFor.current = result.assist.id;
    onSettledRef.current?.(result);
  }, [result]);

  const stop = async () => {
    if (sessionId === null) return;
    const sdk = await loadSdk();
    await sdk?.abortSession(sessionId).catch(() => false);
    refresh();
  };

  return { result, live, activity, stop, refresh };
}

export function AssistPanel({
  s,
  state,
  actions,
}: {
  s: Strings;
  state: ReturnType<typeof useAssist>;
  actions?: (result: AssistResult) => ReactNode;
}) {
  const { result, live, activity } = state;
  if (result === null) return null;
  const { assist } = result;
  if (assist.status === "failed") {
    return (
      <Notice tone="danger" variant="inline">
        {s.assist.failed(assist.error ?? "")}
      </Notice>
    );
  }
  if (assist.status === "running") {
    return (
      <section className="lf-assist" aria-live="polite">
        <div className="lf-assist-head">
          <Spinner size="sm" label={s.assist.working} />
          <span>{s.assist.working}</span>
          {activity !== null ? <span className="lf-muted">{activity === "thinking" ? s.assist.thinking : s.assist.tools[activity]}</span> : null}
          <span className="lf-grow" />
          <Button size="sm" variant="ghost" onClick={() => void state.stop()} leading={<GlyphIcon d={ICONS.stopCircle} />}>
            {s.assist.stop}
          </Button>
        </div>
        {live !== "" ? (
          <div className="lf-assist-body">
            <AssistantText text={live} streaming />
          </div>
        ) : null}
      </section>
    );
  }
  return (
    <section className="lf-assist">
      {assist.answer ? (
        <div className="lf-assist-body">
          <AssistantText text={assist.answer} streaming={false} />
        </div>
      ) : null}
      {actions ? <div className="lf-assist-actions">{actions(result)}</div> : null}
    </section>
  );
}
