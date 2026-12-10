/**
 * The approvals an AI assist's Session waits on, and the card that answers them.
 *
 * An assist's Session runs every tool call (`allow-all`), except a command the Project's command
 * policy asks about — `rm -rf` and the like — which waits for a person whatever the mode. Nobody
 * would see it: the Session is not in the chat's list, and the assist line would say "Running a
 * command" for good. So while an assist runs, the page asks the server which calls its Session
 * waits on (`GET …/sessions/<id>/approvals?wait=…`, the signed-in reader's door the page SDK's
 * `transport` reaches) and shows each with Allow and Deny (`POST …/approvals/<toolCallId>`).
 */
import { useEffect, useState } from "react";
import { Button, GlyphIcon, ICONS, Notice } from "@prismshadow/penguin-ui";
import { loadSdk } from "./sdk.js";
import type { Strings } from "./strings.js";

/** One call the Session waits on: the `tool_call` record's payload. */
export interface PendingApproval {
  tool_call: { tool_call_id: string; name?: string; arguments?: unknown };
}

/** How long one look waits on the server for a call to appear, in seconds. */
const WAIT_S = 25;
const COMMAND_CAP = 600;

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const sessionPath = (sessionId: string) => `/sessions/${encodeURIComponent(sessionId)}`;

/** What a call would run: the command (`cmd`, `command`, typed `chars`), and the description it gave. */
export function describeCall(args: unknown): { command: string; description: string } {
  let v: unknown = args;
  if (typeof args === "string") {
    try {
      v = JSON.parse(args) as unknown;
    } catch {
      return { command: args.slice(0, COMMAND_CAP), description: "" };
    }
  }
  const a = typeof v === "object" && v !== null ? (v as Record<string, unknown>) : {};
  const raw = [a.cmd, a.command, a.chars].find((x): x is string | string[] => typeof x === "string" || Array.isArray(x));
  const command = Array.isArray(raw) ? raw.filter((x) => typeof x === "string").join(" ") : (raw ?? "");
  const description = typeof a.description === "string" ? a.description.trim() : "";
  return { command: command.length > COMMAND_CAP ? `${command.slice(0, COMMAND_CAP - 1)}…` : command, description };
}

/** The calls Session `sessionId` waits on while `running`, and the way to answer one. */
export function useApprovals(sessionId: string | null, running: boolean) {
  const [pending, setPending] = useState<PendingApproval[]>([]);
  const [tick, setTick] = useState(0);
  const [deciding, setDeciding] = useState<string | null>(null);

  useEffect(() => {
    if (!running || sessionId === null) {
      setPending([]);
      return;
    }
    let live = true;
    const abort = new AbortController();
    void (async () => {
      const sdk = await loadSdk();
      const transport = sdk?.transport;
      if (transport === undefined) return;
      while (live) {
        if (document.hidden) {
          await pause(2000);
          continue;
        }
        try {
          const res = await transport.get<{ approvals?: PendingApproval[] }>(`${sessionPath(sessionId)}/approvals?wait=${WAIT_S}`, { signal: abort.signal });
          if (!live) return;
          const list = res.body?.approvals ?? [];
          setPending(list);
          // The server answers at once while one waits: look again in a moment, not in a busy loop.
          if (list.length > 0) await pause(3000);
        } catch {
          if (!live) return;
          await pause(5000);
        }
      }
    })();
    return () => {
      live = false;
      abort.abort();
    };
  }, [sessionId, running, tick]);

  const decide = async (toolCallId: string, decision: "allow" | "deny") => {
    if (sessionId === null) return;
    setDeciding(toolCallId);
    try {
      const sdk = await loadSdk();
      // Already decided elsewhere (another tab): the next look drops it either way.
      await sdk?.transport?.post(`${sessionPath(sessionId)}/approvals/${encodeURIComponent(toolCallId)}`, { decision }).catch(() => undefined);
      setPending((prev) => prev.filter((p) => p.tool_call.tool_call_id !== toolCallId));
    } finally {
      setDeciding(null);
      setTick((n) => n + 1);
    }
  };

  return { pending, decide, deciding };
}

export type Approvals = ReturnType<typeof useApprovals>;

/** Each call the Session waits on: what it would run, with Allow and Deny. */
export function ApprovalCards({ s, approvals }: { s: Strings; approvals: Approvals }) {
  if (approvals.pending.length === 0) return null;
  return (
    <div className="lf-approvals">
      {approvals.pending.map((p) => {
        const id = p.tool_call.tool_call_id;
        const { command, description } = describeCall(p.tool_call.arguments);
        const busy = approvals.deciding === id;
        return (
          <Notice key={id} tone="attention" variant="callout" glyph={ICONS.shieldAlert} title={s.approval.title} role="alert">
            {description !== "" ? <p className="lf-approval-what">{description}</p> : null}
            {command !== "" ? <code className="lf-approval-command">{command}</code> : <p className="lf-muted">{p.tool_call.name ?? ""}</p>}
            <p className="lf-muted lf-note">{s.approval.why}</p>
            <div className="lf-approval-actions">
              <Button size="sm" variant="secondary" disabled={approvals.deciding !== null} loading={busy} onClick={() => void approvals.decide(id, "allow")} leading={<GlyphIcon d={ICONS.check} />}>
                {s.approval.allow}
              </Button>
              <Button size="sm" variant="ghost" disabled={approvals.deciding !== null} onClick={() => void approvals.decide(id, "deny")} leading={<GlyphIcon d={ICONS.cross} />}>
                {s.approval.deny}
              </Button>
            </div>
          </Notice>
        );
      })}
    </div>
  );
}
