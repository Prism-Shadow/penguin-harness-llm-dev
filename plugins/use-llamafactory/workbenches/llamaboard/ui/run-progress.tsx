/**
 * A run's state at a glance, shared by the task list and a task's header: its status as the
 * run-state icon with the word and the reason in its tooltip, and its progress as a bar with
 * step / total and the time left (a queued run says which GPUs it waits for).
 */
import { ProgressBar, StatusIcon } from "@prismshadow/penguin-ui";
import type { RunState } from "@prismshadow/penguin-ui";
import { failureText } from "./failure-text.js";
import { DASH } from "./format.js";
import type { Strings } from "./strings.js";
import type { RunStatus, RunSummary } from "./types.js";

const STATE: Record<RunStatus, RunState> = { queued: "waiting", running: "running", done: "done", failed: "failed", stopped: "stopped" };
const FILL: Record<RunStatus, "accent" | "done" | "danger" | "neutral" | "attention"> = {
  queued: "attention",
  running: "accent",
  done: "done",
  failed: "danger",
  stopped: "neutral",
};

export function RunStatusIcon({ s, run, size = "md" }: { s: Strings; run: RunSummary; size?: "sm" | "md" }) {
  const word = s.status[run.status];
  const label = run.status === "failed" && run.failure !== null ? `${word}: ${failureText(s, run.failure.kind, run.finetuningType)}` : word;
  return (
    <span className="lf-status" data-tooltip={label}>
      <StatusIcon state={STATE[run.status]} size={size} label={label} />
    </span>
  );
}

export function RunProgress({ s, run, wide = false }: { s: Strings; run: RunSummary; wide?: boolean }) {
  if (run.status === "queued") {
    return <span className="lf-muted lf-num">{s.tasks.waitingFor((run.launch?.gpus ?? []).join(", ") || DASH)}</span>;
  }
  if (run.step === null && run.status !== "running") return <span className="lf-muted">{DASH}</span>;
  const pct = run.percentage ?? (run.step !== null && run.totalSteps ? (run.step / run.totalSteps) * 100 : null);
  const done = run.status === "done";
  const steps = run.step === null ? DASH : run.totalSteps === null ? String(run.step) : `${run.step} / ${run.totalSteps}`;
  return (
    <span className={wide ? "lf-progress lf-progress-wide" : "lf-progress"}>
      <ProgressBar label={s.tasks.progress} value={done ? 100 : (pct ?? 0)} size="xs" tone={FILL[run.status]} indeterminate={run.status === "running" && pct === null} />
      <span className="lf-muted lf-num lf-progress-text">
        {run.step === null && run.status === "running" ? s.tasks.starting : steps}
        {run.status === "running" && run.remaining ? ` · ${s.tasks.left(run.remaining)}` : ""}
      </span>
    </span>
  );
}
