/**
 * A job on screen: one line with its state, elapsed time, progress and spend, an Abort while it
 * runs, the refusal or failure with its next step, and its log on request. The log follows the
 * job with a byte cursor, so a long log is read once.
 */
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Badge, Button, LogView, Notice, ProgressBar } from "@prismshadow/penguin-ui";
import { post, get } from "./api.js";
import { cny, since } from "./format.js";
import type { Strings } from "./strings.js";
import type { ApiErrorBody, Job, JobStatus } from "./types.js";

export const TONE: Record<JobStatus, "success" | "done" | "danger" | "neutral" | "attention"> = {
  running: "success",
  succeeded: "done",
  failed: "danger",
  aborted: "neutral",
  lost: "attention",
};

/** A progress event's done/total, whatever the pipeline named them. */
export function progressShare(progress: Record<string, unknown> | null): { done: number; total: number } | null {
  if (!progress) return null;
  const n = (k: string) => (typeof progress[k] === "number" ? (progress[k] as number) : null);
  const done = n("done") ?? n("completed") ?? n("current") ?? n("n");
  const total = n("total") ?? n("of");
  return done !== null && total !== null && total > 0 ? { done, total } : null;
}

export function ErrorNotice({ s, error }: { s: Strings; error: ApiErrorBody | { message: string; next?: string } | null }) {
  if (!error) return null;
  return (
    <Notice tone="danger" variant="inline" title={s.errors.title}>
      <span>{error.message}</span>
      {error.next ? <span className="rl-next">{s.errors.next(error.next)}</span> : null}
    </Notice>
  );
}

export function LiveLog({ jobId, running, label }: { jobId: string; running: boolean; label: string }) {
  const [lines, setLines] = useState<string[]>([]);
  const cursor = useRef(-32768);
  const box = useRef<HTMLDivElement>(null);
  // Follow the end of the log as it grows.
  useLayoutEffect(() => {
    const pre = box.current?.querySelector("pre");
    if (pre) pre.scrollTop = pre.scrollHeight;
  }, [lines]);
  useEffect(() => {
    cursor.current = -32768;
    setLines([]);
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = async () => {
      try {
        // Read to the end, a chunk at a time, then wait for more while the job runs.
        for (let i = 0; i < 20; i++) {
          const slice = await get<{ text: string; cursor: number; size: number }>(`/jobs/${jobId}/logs?cursor=${cursor.current}`);
          if (!live) return;
          cursor.current = slice.cursor;
          if (slice.text !== "") {
            const fresh = slice.text.replace(/\r/g, "\n").split("\n").filter((line) => line.trim() !== "");
            setLines((prev) => [...prev, ...fresh].slice(-400));
          }
          if (slice.text === "" || slice.cursor >= slice.size) break;
        }
      } catch {
        // the next read tries again
      }
      if (live && running) timer = setTimeout(() => void read(), 2000);
    };
    void read();
    return () => {
      live = false;
      if (timer) clearTimeout(timer);
    };
  }, [jobId, running]);
  return (
    <div ref={box}>
      <LogView lines={lines.length > 0 ? lines : [" "]} maxHeight="lg" highlightLast={running} label={label} className="rl-log" />
    </div>
  );
}

export function JobLine({
  s,
  job,
  budgetCny,
  onChange,
  showLog = true,
  showKind = true,
  showAbort = true,
}: {
  s: Strings;
  job: Job;
  budgetCny?: number;
  onChange?: () => void;
  showLog?: boolean;
  /** Off where the row already says what the job is (beside its own Start button). */
  showKind?: boolean;
  /** Off where another control stops it (a deployment's Stop). */
  showAbort?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [aborting, setAborting] = useState(false);
  const share = progressShare(job.progress);
  const running = job.status === "running";
  const abort = async () => {
    setAborting(true);
    try {
      await post(`/jobs/${job.id}/abort`);
    } finally {
      setAborting(false);
      onChange?.();
    }
  };
  return (
    <div className="rl-job">
      <div className="rl-job-row">
        {showKind ? <span className="rl-job-kind">{s.kinds[job.kind]}</span> : null}
        <Badge tone={TONE[job.status]}>{s.status[job.status]}</Badge>
        <span className="rl-muted rl-num" title={s.job.elapsed}>
          {since(job.startedAt, job.endedAt)}
        </span>
        {job.spentCny !== null ? (
          <span className="rl-muted rl-num" title={s.job.spent}>
            {cny(job.spentCny, 3)}
            {budgetCny !== undefined ? ` / ${cny(budgetCny, 0)}` : ""}
          </span>
        ) : null}
        {share && running ? (
          <span className="rl-muted rl-num">
            {share.done} / {share.total}
          </span>
        ) : null}
        <span className="rl-spacer" />
        {showLog ? (
          <Button variant="ghost" size="sm" onClick={() => setOpen((v) => !v)}>
            {open ? s.job.hideLog : s.job.showLog}
          </Button>
        ) : null}
        {running && showAbort ? (
          <Button variant="secondary" size="sm" onClick={() => void abort()} loading={aborting}>
            {s.job.abort}
          </Button>
        ) : null}
      </div>
      {running && share ? <ProgressBar value={share.done} max={share.total} size="xs" label={s.job.progress} /> : null}
      {job.error ? <ErrorNotice s={s} error={job.error} /> : null}
      {open ? <LiveLog jobId={job.id} running={running} label={s.job.log} /> : null}
    </div>
  );
}
