/**
 * The LlamaFactory workbench: a small training app in one tab.
 *
 *   New run     — say what to train (AI fills the form) or fill it in; Start
 *   Tasks       — every run, newest first, with its status and progress
 *   a task      — its curves, config, results and log; a failure in plain words
 *
 * One tab with its own navigation rather than a tab per view: the flow crosses the views all the
 * time (Start opens the list with the new run picked out, Retrain opens the launch page
 * prefilled), and a page cannot switch the host's tabs. Where the user is lives in the app's
 * address (./place.ts), so a reload, a link, Back and Forward come back to it.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { Button, EmptyState, Spinner, Tabs, TooltipLayer } from "@prismshadow/penguin-ui";
import { get } from "./api.js";
import { useLang, usePoll } from "./hooks.js";
import { LaunchView } from "./launch-view.js";
import { parsePlace, placeOf } from "./place.js";
import type { Place } from "./place.js";
import { useRunActions } from "./run-actions.js";
import type { ChatModel } from "./sdk.js";
import { DICTIONARIES } from "./strings.js";
import { TaskDetail } from "./task-detail.js";
import { TasksView } from "./tasks-view.js";
import type { EnvReport, RunSummary } from "./types.js";

/** The AI model picked on the launch page, which the failure view's assist uses too. */
function storedModel(): ChatModel | null {
  try {
    const v = JSON.parse(localStorage.getItem("lf-ai-model") ?? "null") as unknown;
    if (typeof v === "object" && v !== null && typeof (v as ChatModel).provider === "string" && typeof (v as ChatModel).modelId === "string") return v as ChatModel;
  } catch {
    // none kept
  }
  return null;
}

function App() {
  const lang = useLang();
  const s = DICTIONARIES[lang];
  const initial = useMemo(() => parsePlace(location.hash), []);
  const [place, setPlace] = useState<Place>(initial);
  const go = useCallback((next: Place) => setPlace(next), []);
  const [loaded, refreshRuns] = usePoll(() => get<{ runsRoot: string; runs: RunSummary[] }>("/runs"), 3000, []);
  const [envLoaded, refreshEnv] = usePoll(() => get<EnvReport>("/env"), place.view === "new" || place.view === "home" ? 5000 : 30_000, [place.view]);
  const env = envLoaded.state === "ready" ? envLoaded.value : null;
  const actions = useRunActions(s, {
    go,
    onChanged: refreshRuns,
    onDeleted: (run) => setPlace((p) => (p.view === "task" && p.run === run ? { view: "tasks", sel: null } : p)),
  });

  // Keep the place in the app's address, and follow the host when its address moves.
  useEffect(() => {
    const at = placeOf(place);
    history.replaceState(null, "", at === "" ? location.pathname + location.search : `#${at}`);
    if (window.parent !== window) window.parent.postMessage({ type: "penguin:location", at: at === "" ? "/" : at }, location.origin);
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

  if (loaded.state === "loading")
    return (
      <div className="lf-center">
        <Spinner label={s.app.loading} />
      </div>
    );
  if (loaded.state === "failed")
    return (
      <div className="lf-center">
        <EmptyState title={s.app.loadFailed} description={loaded.error} action={<Button onClick={refreshRuns}>{s.app.retry}</Button>} />
      </div>
    );

  const runs = loaded.value.runs;
  // Home is the task list when there are runs, the launch page when there are none.
  const shown: Place = place.view === "home" ? (runs.length > 0 ? { view: "tasks", sel: null } : { view: "new", from: null, draft: null }) : place;
  const nav = shown.view === "new" ? "launch" : "tasks";

  let body: ReactNode;
  if (shown.view === "new") body = <LaunchView s={s} env={env} runs={runs} place={shown} go={go} refreshEnv={refreshEnv} />;
  else if (shown.view === "tasks") body = <TasksView s={s} runs={runs} sel={shown.sel} go={go} actions={actions} />;
  else if (shown.view === "task") body = <TaskDetail s={s} runs={runs} place={shown} go={go} actions={actions} model={storedModel()} />;

  return (
    <div className="lf-page">
      <TooltipLayer />
      <header className="lf-top">
        <Tabs
          items={[
            { key: "launch" as const, label: s.nav.launch },
            { key: "tasks" as const, label: s.nav.tasks },
          ]}
          active={nav}
          onChange={(key) => go(key === "launch" ? { view: "new", from: null, draft: null } : { view: "tasks", sel: null })}
        />
      </header>
      <main className="lf-main">{body}</main>
      {actions.modal}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
