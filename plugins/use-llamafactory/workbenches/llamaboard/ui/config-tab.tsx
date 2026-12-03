/** Config: the YAML the run was started with, as the Agent saved it beside the run. */
import { CodeBlock, EmptyState, Spinner } from "@prismshadow/penguin-ui";
import { get, runPath } from "./api.js";
import { usePoll } from "./hooks.js";
import type { Strings } from "./strings.js";
import type { RunConfig } from "./types.js";

export function ConfigTab({ s, run, running }: { s: Strings; run: string; running: boolean }) {
  const [loaded] = usePoll(() => get<RunConfig>(runPath(run, "/config")), running ? 10_000 : 0, [run]);
  if (loaded.state === "loading") return <Spinner label={s.app.loading} />;
  if (loaded.state === "failed") return <EmptyState title={s.app.loadFailed} description={loaded.error} dashed />;
  const config = loaded.value;
  if (config.text === null) return <EmptyState title={s.config.missing} description={s.config.missingHint} dashed />;
  return (
    <div className="lf-stack">
      <div className="lf-muted lf-mono">{config.file}</div>
      <CodeBlock language="yaml" code={config.text} />
      {config.truncated ? <p className="lf-muted lf-note">{s.config.truncated}</p> : null}
    </div>
  );
}
