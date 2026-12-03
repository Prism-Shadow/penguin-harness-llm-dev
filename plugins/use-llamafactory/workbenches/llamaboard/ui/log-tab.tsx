/**
 * Log: the end of running_log.txt, following it while the run is running. It stays at the bottom
 * as lines arrive unless the reader has scrolled up to read.
 */
import { useEffect, useRef } from "react";
import { EmptyState, Spinner } from "@prismshadow/penguin-ui";
import { get, runPath } from "./api.js";
import { usePoll } from "./hooks.js";
import type { Strings } from "./strings.js";
import type { RunLog } from "./types.js";

export function LogTab({ s, run, running }: { s: Strings; run: string; running: boolean }) {
  const [loaded] = usePoll(() => get<RunLog>(runPath(run, "/log?lines=400")), running ? 3000 : 0, [run, running]);
  const box = useRef<HTMLPreElement | null>(null);
  const pinned = useRef(true);
  const text = loaded.state === "ready" ? loaded.value.lines.join("\n") : "";
  useEffect(() => {
    const el = box.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  }, [text]);
  if (loaded.state === "loading") return <Spinner label={s.app.loading} />;
  if (loaded.state === "failed") return <EmptyState title={s.app.loadFailed} description={loaded.error} dashed />;
  const log = loaded.value;
  if (log.file === null) return <EmptyState title={s.log.missing} description={s.log.missingHint} dashed />;
  return (
    <div className="lf-stack">
      <div className="lf-muted lf-mono">
        {log.file}
        {log.truncated ? ` · ${s.log.truncated}` : ""}
      </div>
      <pre
        ref={box}
        className="lf-log"
        tabIndex={0}
        onScroll={(e) => {
          const el = e.currentTarget;
          pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        }}
      >
        {text === "" ? s.log.empty : text}
      </pre>
    </div>
  );
}
