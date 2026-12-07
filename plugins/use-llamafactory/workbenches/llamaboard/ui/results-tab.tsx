/**
 * Results: the metrics LlamaFactory saved when a stage ended (all_results.json and the
 * train / eval / predict files), and the first rows of generated_predictions.jsonl.
 */
import {
  EmptyState,
  RuledSection,
  Spinner,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeaderCell,
  TableRow,
} from "@prismshadow/penguin-ui";
import { get, runPath } from "./api.js";
import { compact, DASH } from "./format.js";
import { usePoll } from "./hooks.js";
import type { Strings } from "./strings.js";
import type { MetricValue, RunResults } from "./types.js";

const value = (v: MetricValue) => (typeof v === "number" ? compact(v) : v === null ? DASH : String(v));

export function ResultsTab({ s, run, running }: { s: Strings; run: string; running: boolean }) {
  const [loaded] = usePoll(() => get<RunResults>(runPath(run, "/results?rows=20")), running ? 10_000 : 0, [run, running]);
  if (loaded.state === "loading") return <Spinner label={s.app.loading} />;
  if (loaded.state === "failed") return <EmptyState title={s.app.loadFailed} description={loaded.error} dashed />;
  const { metrics, predictions } = loaded.value;
  if (metrics.length === 0 && predictions === null) return <EmptyState title={s.results.none} description={s.results.noneRunning} dashed />;
  return (
    <div className="lf-stack">
      {metrics.length > 0 ? (
        <RuledSection title={s.results.metrics}>
          <div className="lf-metrics">
            {metrics.map((m) => (
              <div key={m.file} className="lf-cell">
                <h3 className="lf-h3 lf-mono">{m.file}</h3>
                <Table size="sm">
                  <TableHead>
                    <TableHeaderCell>{s.results.metric}</TableHeaderCell>
                    <TableHeaderCell align="right">{s.results.value}</TableHeaderCell>
                  </TableHead>
                  <TableBody>
                    {Object.entries(m.values).map(([key, v]) => (
                      <TableRow key={key}>
                        <TableCell>
                          <span className="lf-mono">{key}</span>
                        </TableCell>
                        <TableCell numeric>{value(v)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ))}
          </div>
        </RuledSection>
      ) : null}
      {predictions !== null ? (
        <RuledSection
          title={s.results.predictions}
          actions={<span className="lf-muted lf-num">{s.results.shown(predictions.rows.length, predictions.total)}</span>}
        >
          <div className="lf-scroll-x">
            <Table size="sm">
              <TableHead>
                <TableHeaderCell>#</TableHeaderCell>
                <TableHeaderCell>{s.results.prompt}</TableHeaderCell>
                <TableHeaderCell>{s.results.predict}</TableHeaderCell>
                <TableHeaderCell>{s.results.label}</TableHeaderCell>
              </TableHead>
              <TableBody>
                {predictions.rows.map((row, i) => (
                  <TableRow key={i}>
                    <TableCell numeric>{i + 1}</TableCell>
                    <TableCell>
                      <pre className="lf-cell-text lf-prompt-cell">{row.prompt}</pre>
                    </TableCell>
                    <TableCell>
                      <pre className="lf-cell-text">{row.predict}</pre>
                    </TableCell>
                    <TableCell>
                      <pre className="lf-cell-text">{row.label}</pre>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </RuledSection>
      ) : null}
    </div>
  );
}
