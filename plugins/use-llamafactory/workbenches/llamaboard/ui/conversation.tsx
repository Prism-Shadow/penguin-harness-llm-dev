/**
 * The launch page's conversation with the Agent: each message the user sent, and under it what
 * the Agent said once it was done — the summary it wrote for the user — or, while it works, the
 * steps it is taking as they happen (fetching data, converting it, registering it, writing the
 * config), followed live over the page SDK, with Stop. The turns are the handler's record
 * (`GET /assists/<id>/thread`); the steps are only what this page saw.
 */
import { Button, GlyphIcon, ICONS, Notice, Spinner } from "@prismshadow/penguin-ui";
import type { AgentStep, AssistResult, ToolKind } from "./assist-panel.js";
import type { Strings } from "./strings.js";
import type { Problem, ThreadTurn } from "./types.js";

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

export function Conversation({
  s,
  turns,
  live,
  last,
  onStop,
}: {
  s: Strings;
  turns: ThreadTurn[];
  /** The steps of the turn running now, as this page saw them. */
  live: AgentStep[];
  /** The newest turn's full result, for what the handler found wrong with its draft. */
  last: AssistResult | null;
  onStop: () => void;
}) {
  if (turns.length === 0) return null;
  const problems: Problem[] = last !== null && last.assist.id === turns[turns.length - 1]!.id ? last.problems : [];
  return (
    <ol className="lf-thread" aria-live="polite">
      {turns.map((turn, i) => {
        const newest = i === turns.length - 1;
        return (
          <li key={turn.id} className="lf-turn">
            {turn.request ? (
              <div className="lf-turn-user">
                <span className="lf-sr">{s.assist.you}</span>
                <p className="lf-turn-text">{turn.request}</p>
              </div>
            ) : null}
            <div className="lf-turn-ai">
              <span className="lf-summary-mark" aria-hidden="true">
                <GlyphIcon d={ICONS.sparkles} />
              </span>
              <div className="lf-summary-body">
                <span className="lf-sr">{s.assist.ai}</span>
                {turn.status === "running" ? (
                  <>
                    <div className="lf-assist-line">
                      <Spinner size="sm" label={s.assist.configuring} />
                      <span>{s.assist.configuring}</span>
                      <span className="lf-grow" />
                      {newest ? (
                        <Button size="sm" variant="ghost" onClick={onStop} leading={<GlyphIcon d={ICONS.stopCircle} />}>
                          {s.assist.stop}
                        </Button>
                      ) : null}
                    </div>
                    {newest ? <Steps s={s} steps={live} /> : null}
                  </>
                ) : turn.status === "failed" ? (
                  <Notice tone="danger" variant="inline">
                    {s.assist.failed(turn.error ?? "")}
                  </Notice>
                ) : (
                  <>
                    <p className="lf-summary-text">{turn.summary ?? s.assist.noSummary}</p>
                    {newest && problems.length > 0 ? (
                      <p className="lf-muted lf-note">
                        {s.assist.problems} {problems.map((p) => s.problem(p)).join(" ")}
                      </p>
                    ) : null}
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
