/**
 * The LlamaFactory workbench: a read-only view of the runs the Agent starts, laid out like
 * LlamaBoard — Runs, Curves, Config, Results and Log. The tab, the run and the runs compared live
 * in the app's address (`penguin:location`), so a reload or a link comes back to the same place.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { Button, EmptyState, Select, Spinner, Tabs } from "@prismshadow/penguin-ui";
import { get } from "./api.js";
import { ConfigTab } from "./config-tab.js";
import { CurvesTab } from "./curves-tab.js";
import { useLang, usePoll } from "./hooks.js";
import { LogTab } from "./log-tab.js";
import { ResultsTab } from "./results-tab.js";
import { RunsTab, StatusBadge } from "./runs-tab.js";
import type { TabKey } from "./strings.js";
import { DICTIONARIES } from "./strings.js";
import type { RunSummary } from "./types.js";

const TAB_KEYS: readonly TabKey[] = ["runs", "curves", "config", "results", "log"];
const DEFAULT_SMOOTHING = 0.6;

interface Place {
  tab: TabKey;
  run: string | null;
  compare: string[];
  smoothing: number;
}

/** `/<tab>?run=…&compare=a,b&smooth=0.6`, the place inside the page. */
function parsePlace(at: string): Place {
  const [pathPart = "", query = ""] = at.replace(/^#/, "").split("?");
  const key = pathPart.replace(/^\//, "");
  const params = new URLSearchParams(query);
  const smooth = Number(params.get("smooth"));
  return {
    tab: (TAB_KEYS as readonly string[]).includes(key) ? (key as TabKey) : "runs",
    run: params.get("run") || null,
    compare: (params.get("compare") ?? "").split(",").filter((name) => name !== ""),
    smoothing: params.has("smooth") && Number.isFinite(smooth) ? Math.min(Math.max(smooth, 0), 0.99) : DEFAULT_SMOOTHING,
  };
}

function placeOf(p: Place): string {
  const params = new URLSearchParams();
  if (p.run) params.set("run", p.run);
  if (p.tab === "curves" && p.compare.length > 0) params.set("compare", p.compare.join(","));
  if (p.smoothing !== DEFAULT_SMOOTHING) params.set("smooth", String(p.smoothing));
  const q = params.toString();
  return `/${p.tab}${q ? `?${q}` : ""}`;
}

function App() {
  const lang = useLang();
  const s = DICTIONARIES[lang];
  const initial = useMemo(() => parsePlace(location.hash), []);
  const [place, setPlace] = useState<Place>(initial);
  const update = useCallback((next: Partial<Place>) => setPlace((prev) => ({ ...prev, ...next })), []);
  const [loaded, refresh] = usePoll(() => get<{ runsRoot: string; runs: RunSummary[] }>("/runs"), 3000, []);

  // Keep the place in the app's address, and follow the host when its address moves.
  useEffect(() => {
    const at = placeOf(place);
    history.replaceState(null, "", `#${at}`);
    if (window.parent !== window) window.parent.postMessage({ type: "penguin:location", at }, location.origin);
  }, [place]);
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.source !== window.parent || event.origin !== location.origin) return;
      const data = event.data as { type?: string; at?: unknown };
      if (data?.type !== "penguin:location" || typeof data.at !== "string") return;
      setPlace(parsePlace(data.at));
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, []);

  // Default to the newest run.
  const runs = loaded.state === "ready" ? loaded.value.runs : [];
  useEffect(() => {
    if (place.run === null && runs.length > 0) update({ run: runs[0]!.name });
  }, [runs, place.run, update]);

  if (loaded.state === "loading")
    return (
      <div className="lf-center">
        <Spinner label={s.app.loading} />
      </div>
    );
  if (loaded.state === "failed")
    return (
      <div className="lf-center">
        <EmptyState title={s.app.loadFailed} description={loaded.error} action={<Button onClick={refresh}>{s.app.retry}</Button>} />
      </div>
    );

  const { runsRoot } = loaded.value;
  const current = runs.find((r) => r.name === place.run);
  const chosen = place.compare.length > 0 ? place.compare : current ? [current.name] : [];
  const perRun = place.tab === "config" || place.tab === "results" || place.tab === "log";
  const open = (run: string) => update({ tab: "curves", run, compare: [run] });

  let body: ReactNode;
  if (place.tab === "runs" || runs.length === 0) body = <RunsTab s={s} runs={runs} runsRoot={runsRoot} onOpen={open} />;
  else if (place.tab === "curves")
    body = (
      <CurvesTab
        s={s}
        runs={runs}
        chosen={chosen}
        setChosen={(compare) => update({ compare })}
        smoothing={place.smoothing}
        setSmoothing={(smoothing) => update({ smoothing })}
      />
    );
  else if (!current) body = <EmptyState title={place.run ? s.runGone : s.noRunSelected} dashed />;
  // Keyed by the run, so switching runs never shows the previous run's content under the new name.
  else if (place.tab === "config") body = <ConfigTab key={current.name} s={s} run={current.name} running={current.status === "running"} />;
  else if (place.tab === "results") body = <ResultsTab key={current.name} s={s} run={current.name} running={current.status === "running"} />;
  else body = <LogTab key={current.name} s={s} run={current.name} running={current.status === "running"} />;

  return (
    <div className="lf-page">
      <header className="lf-top">
        <Tabs items={TAB_KEYS.map((key) => ({ key, label: s.tabs[key] }))} active={place.tab} onChange={(tab) => update({ tab })} />
        {perRun && runs.length > 0 ? (
          <div className="lf-top-run">
            <Select size="sm" aria-label={s.pick.run} value={current?.name ?? ""} onChange={(e) => update({ run: e.target.value || null })}>
              {current ? null : <option value="">{s.noRunSelected}</option>}
              {runs.map((run) => (
                <option key={run.name} value={run.name}>
                  {run.name}
                </option>
              ))}
            </Select>
            {current ? <StatusBadge s={s} run={current} /> : null}
          </div>
        ) : null}
      </header>
      <main className="lf-main">{body}</main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
