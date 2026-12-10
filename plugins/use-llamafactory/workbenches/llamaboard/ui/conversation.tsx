/**
 * The launch page's conversation with the Agent: each message the user sent and, under it, the
 * Agent's turn — while it works, the steps it takes as they happen (fetching data, converting it,
 * registering it, writing the config), followed live over the page SDK, with Stop; once done, the
 * summary it wrote for the user and, under it, what the caller draws for that turn: its checklist
 * and, once confirmed, the started message (./launch-view.tsx). A Retrain is a turn of its own,
 * first, with no Agent in it. The turns are the handler's record (`GET /assists/<id>/thread`); the
 * steps are only what this page saw.
 */
import type { ReactNode } from "react";
import { Button, GlyphIcon, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import { ApprovalCards } from "./approvals.js";
import { WorkingDetail } from "./assist-panel.js";
import type { AgentStep, ToolKind, useAssist } from "./assist-panel.js";
import type { Strings } from "./strings.js";
import type { ThreadTurn } from "./types.js";

const STEP_ICON: Record<ToolKind, string> = {
  command: ICONS.terminalPrompt,
  read: ICONS.eye,
  write: ICONS.penLine,
  search: ICONS.globe,
  other: ICONS.wrench,
};

function Steps({ s, steps }: { s: Strings; steps: AgentStep[] }) {
  if (steps.length === 0) return null;
  return (
    <ol className="lf-steps" aria-label={s.assist.configuring}>
      {steps.map((step, i) => (
        <li key={step.key} className="lf-step" data-last={i === steps.length - 1 || undefined}>
          <GlyphIcon d={STEP_ICON[step.kind]} />
          <span className="lf-step-text">{step.text !== "" ? step.text : s.assist.tools[step.kind]}</span>
        </li>
      ))}
    </ol>
  );
}

function UserLine({ s, text }: { s: Strings; text: string }) {
  return (
    <div className="lf-turn-user">
      <span className="lf-sr">{s.assist.you}</span>
      <p className="lf-turn-text">{text}</p>
    </div>
  );
}

/** A turn the page makes itself, with no Agent: a Retrain's checklist. */
export interface LocalTurn {
  key: string;
  request: string;
  body: ReactNode;
}

export function Conversation({
  s,
  turns,
  live,
  working,
  onStop,
  local,
  below,
}: {
  s: Strings;
  turns: ThreadTurn[];
  /** The steps of the turn running now, as this page saw them. */
  live: AgentStep[];
  /** What the running turn is doing, and the approvals its Session waits on. */
  working: Pick<ReturnType<typeof useAssist>, "activity" | "approvals">;
  onStop: () => void;
  local: LocalTurn | null;
  /** What goes under a completed turn's summary: its checklist, the run it started. */
  below: (turn: ThreadTurn) => ReactNode;
}) {
  if (turns.length === 0 && local === null) return null;
  return (
    <ol className="lf-thread">
      {local !== null ? (
        <li key={local.key} className="lf-turn">
          <UserLine s={s} text={local.request} />
          <div className="lf-turn-local">{local.body}</div>
        </li>
      ) : null}
      {turns.map((turn, i) => {
        const newest = i === turns.length - 1;
        return (
          <li key={turn.id} className="lf-turn">
            {turn.request ? <UserLine s={s} text={turn.request} /> : null}
            <div className="lf-turn-ai">
              <span className="lf-summary-mark" aria-hidden="true">
                <GlyphIcon d={ICONS.sparkles} />
              </span>
              <div className="lf-summary-body">
                <span className="lf-sr">{s.assist.ai}</span>
                {turn.status === "running" ? (
                  <div aria-live="polite">
                    <div className="lf-assist-line">
                      <Spinner size="sm" label={s.assist.configuring} />
                      <span>{s.assist.configuring}</span>
                      {newest ? <WorkingDetail s={s} state={working} since={turn.createdAt} /> : null}
                      <span className="lf-grow" />
                      {newest ? (
                        <Button size="sm" variant="ghost" onClick={onStop} leading={<GlyphIcon d={ICONS.stopCircle} />}>
                          {s.assist.stop}
                        </Button>
                      ) : null}
                    </div>
                    {newest ? <Steps s={s} steps={live} /> : null}
                    {newest ? <ApprovalCards s={s} approvals={working.approvals} /> : null}
                  </div>
                ) : turn.status === "failed" ? (
                  <Notice tone="danger" variant="inline">
                    {s.assist.failed(turn.error ?? "")}
                  </Notice>
                ) : (
                  <>
                    <p className="lf-summary-text" aria-live="polite">
                      {turn.summary ?? (turn.draft !== null ? s.assist.noSummary : s.assist.noAnswer)}
                    </p>
                    {below(turn)}
                  </>
                )}
              </div>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
