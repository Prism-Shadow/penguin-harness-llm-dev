/**
 * One AI assist on screen: while it works, one line saying what the Agent is doing, followed live
 * over the page SDK (one reader, for the assist shown, closed when it ends or the page hides),
 * with a Stop button; once it ends, what the caller makes of its result — the summary the Agent
 * wrote for the user, never its raw final message. The handler stays the record: the page polls
 * it while the assist runs and re-reads it on the Session's `task_end`.
 *
 * The reader also keeps the last few steps the Agent took — each tool call with the plain
 * description the Agent gave it — for the launch page's conversation to show as they happen.
 */
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Button, GlyphIcon, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import { get } from "./api.js";
import { usePoll } from "./hooks.js";
import { loadSdk } from "./sdk.js";
import type { SessionReader } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, LaunchDraft, Problem } from "./types.js";

export interface AssistResult {
  assist: AssistView;
  draft: LaunchDraft | null;
  /** What the Agent wrote for the user: plain words, no paths. */
  summary: string | null;
  problems: Problem[];
}

export type ToolKind = "command" | "read" | "write" | "search" | "other";

/** One step the Agent took: the kind of tool, and what it said it was doing (or the file it touched). */
export interface AgentStep {
  key: string;
  kind: ToolKind;
  text: string;
}

const MAX_STEPS = 6;
const STEP_TEXT_CAP = 160;

/** What a tool call says about itself: its `description`, else a title, a query or a file's name. */
function stepText(args: unknown): string {
  let v: unknown = args;
  if (typeof v === "string") {
    try {
      v = JSON.parse(v) as unknown;
    } catch {
      return "";
    }
  }
  if (typeof v !== "object" || v === null) return "";
  const a = v as Record<string, unknown>;
  const pick = [a.description, a.title, a.query, a.url].find((x): x is string => typeof x === "string" && x.trim() !== "");
  const file = [a.path, a.file_path, a.filePath].find((x): x is string => typeof x === "string" && x !== "");
  const text = (pick ?? (file !== undefined ? file.split(/[\\/]/).pop() ?? "" : "")).replace(/\s+/g, " ").trim();
  return text.length > STEP_TEXT_CAP ? `${text.slice(0, STEP_TEXT_CAP - 1)}…` : text;
}

function toolKind(name: string): ToolKind {
  if (/exec|shell|bash|command|terminal/i.test(name)) return "command";
  if (/read|view|list|glob|grep|cat/i.test(name)) return "read";
  if (/write|edit|patch|create/i.test(name)) return "write";
  if (/search|fetch|web/i.test(name)) return "search";
  return "other";
}

/** Follows assist `id`: its saved state, and what the Agent is doing while it runs. */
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
  const [activity, setActivity] = useState<ToolKind | "thinking" | null>(null);
  const [steps, setSteps] = useState<AgentStep[]>([]);
  useEffect(() => setSteps([]), [id]);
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
      // Enough of the tail to show the last few steps again after a reload.
      const r = sdk.followSession(sessionId, { tailLimit: 200 });
      reader.current = r;
      r.on("event", ({ record }) => {
        if (record.origin !== undefined && record.origin !== null) return;
        const p = record.payload;
        if (p.type === "request_begin" || p.type === "partial_thinking") setActivity("thinking");
        else if (p.type === "tool_call") {
          const kind = toolKind(typeof p.name === "string" ? p.name : "");
          setActivity(kind);
          const key = typeof p.tool_call_id === "string" ? p.tool_call_id : `${Date.now()}-${Math.random()}`;
          const step = { key, kind, text: stepText(p.arguments) };
          setSteps((prev) => (prev.some((x) => x.key === key) ? prev : [...prev, step].slice(-MAX_STEPS)));
        } else if (p.type === "task_end") {
          refresh();
        }
      });
      r.on("reset", () => {
        setActivity(null);
        setSteps([]);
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

  return { result, activity, steps, stop, refresh };
}

export function AssistPanel({
  s,
  state,
  working,
  done,
}: {
  s: Strings;
  state: ReturnType<typeof useAssist>;
  /** What the line says while the Agent works: 「AI 正在配置」, …. */
  working: string;
  /** What to show once it has ended well. */
  done: (result: AssistResult) => ReactNode;
}) {
  const { result, activity } = state;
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
      <div className="lf-assist-line" aria-live="polite">
        <Spinner size="sm" label={working} />
        <span>{working}</span>
        {activity !== null ? <span className="lf-muted">{activity === "thinking" ? s.assist.thinking : s.assist.tools[activity]}</span> : null}
        <span className="lf-grow" />
        <Button size="sm" variant="ghost" onClick={() => void state.stop()} leading={<GlyphIcon d={ICONS.stopCircle} />}>
          {s.assist.stop}
        </Button>
      </div>
    );
  }
  return <>{done(result)}</>;
}

/** An assist's summary for the user, with the AI's mark. */
export function AssistSummary({ text, children }: { text: string; children?: ReactNode }) {
  return (
    <div className="lf-summary">
      <span className="lf-summary-mark" aria-hidden="true">
        <GlyphIcon d={ICONS.sparkles} />
      </span>
      <div className="lf-summary-body">
        <p className="lf-summary-text">{text}</p>
        {children}
      </div>
    </div>
  );
}
