/**
 * Router Lab's page, laid out like LlamaBoard: a top row (dataset, model, method, checkpoint)
 * shared by four tabs — Data, Train, Evaluate, Deploy & Test. The tab and the selection live in
 * the app's address (`penguin:location`), so a reload or a link comes back to the same place.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { Button, EmptyState, GlyphIcon, ICONS, ICON_SIZE, IconButton, Input, Select, Spinner, Tabs } from "@prismshadow/penguin-ui";
import { get } from "./api.js";
import { DataTab } from "./data-tab.js";
import { DeployTab } from "./deploy-tab.js";
import { EvalTab } from "./eval-tab.js";
import { useLang, usePoll } from "./hooks.js";
import { Preflight } from "./preflight.js";
import { SettingsDialog } from "./settings-dialog.js";
import type { Strings, TierNames } from "./strings.js";
import { DICTIONARIES, tierNames } from "./strings.js";
import { TrainTab } from "./train-tab.js";
import type { Checkpoint, Overview } from "./types.js";

type TabKey = "data" | "train" | "evaluate" | "deploy";
const TAB_KEYS: readonly TabKey[] = ["data", "train", "evaluate", "deploy"];

export interface Selection {
  run: string | null;
  checkpoint: string | null;
  method: "full" | "lora";
}

export interface TabProps {
  s: Strings;
  /** What the copy calls the two tiers (strings.ts tierNames). */
  t: TierNames;
  overview: Overview;
  selection: Selection;
  select: (next: Partial<Selection>) => void;
  checkpoints: Checkpoint[];
  refresh: () => void;
}

/** `/<tab>?run=…&ckpt=…&method=…`, the place inside the page. */
function parsePlace(at: string): { tab: TabKey; selection: Partial<Selection> } {
  const [pathPart, query = ""] = at.replace(/^#/, "").split("?");
  const tab = (TAB_KEYS as readonly string[]).includes((pathPart ?? "").replace(/^\//, "")) ? ((pathPart ?? "").replace(/^\//, "") as TabKey) : "data";
  const params = new URLSearchParams(query);
  const method = params.get("method");
  return {
    tab,
    selection: {
      ...(params.get("run") ? { run: params.get("run") } : {}),
      ...(params.get("ckpt") ? { checkpoint: params.get("ckpt") } : {}),
      ...(method === "full" || method === "lora" ? { method } : {}),
    },
  };
}

function placeOf(tab: TabKey, sel: Selection): string {
  const params = new URLSearchParams();
  if (sel.run) params.set("run", sel.run);
  if (sel.checkpoint) params.set("ckpt", sel.checkpoint);
  if (sel.method !== "full") params.set("method", sel.method);
  const q = params.toString();
  return `/${tab}${q ? `?${q}` : ""}`;
}

function App() {
  const lang = useLang();
  const s = DICTIONARIES[lang];
  const initial = useMemo(() => parsePlace(location.hash), []);
  const [tab, setTab] = useState<TabKey>(initial.tab);
  const [selection, setSelection] = useState<Selection>({ run: null, checkpoint: null, method: "full", ...initial.selection });
  const [settingsOpen, setSettingsOpen] = useState(false);
  const select = useCallback((next: Partial<Selection>) => setSelection((prev) => ({ ...prev, ...next })), []);

  const [overview, refresh] = usePoll(() => get<Overview>("/overview"), 3000, []);
  const runId = selection.run;
  const [checkpointsLoaded, refreshCheckpoints] = usePoll(
    () => (runId ? get<{ checkpoints: Checkpoint[] }>(`/runs/${runId}/checkpoints`).then((r) => r.checkpoints) : Promise.resolve([] as Checkpoint[])),
    5000,
    [runId],
  );
  const checkpoints = checkpointsLoaded.state === "ready" ? checkpointsLoaded.value : [];

  // Keep the place in the app's address, and follow the host when its address moves.
  useEffect(() => {
    const at = placeOf(tab, selection);
    history.replaceState(null, "", `#${at}`);
    if (window.parent !== window) window.parent.postMessage({ type: "penguin:location", at }, location.origin);
  }, [tab, selection]);
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (event.source !== window.parent || event.origin !== location.origin) return;
      const data = event.data as { type?: string; at?: string };
      if (data?.type !== "penguin:location" || typeof data.at !== "string") return;
      const place = parsePlace(data.at);
      setTab(place.tab);
      setSelection((prev) => ({ ...prev, ...place.selection }));
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, []);

  // Default to the newest run and its newest complete checkpoint.
  const runs = overview.state === "ready" ? overview.value.runs : [];
  useEffect(() => {
    if (selection.run === null && runs.length > 0) select({ run: runs[runs.length - 1]!.id });
  }, [runs.length, selection.run, select, runs]);
  useEffect(() => {
    if (selection.checkpoint !== null && checkpoints.some((c) => c.name === selection.checkpoint)) return;
    const first = checkpoints.find((c) => c.complete);
    if (first && selection.checkpoint !== first.name) select({ checkpoint: first.name });
  }, [checkpoints, selection.checkpoint, select]);

  const refreshAll = useCallback(() => {
    refresh();
    refreshCheckpoints();
  }, [refresh, refreshCheckpoints]);

  if (overview.state === "loading")
    return (
      <div className="rl-center">
        <Spinner label={s.app.loading} />
      </div>
    );
  if (overview.state === "failed")
    return (
      <div className="rl-center">
        <EmptyState title={s.app.loadFailed} description={overview.error} action={<Button onClick={refresh}>{s.app.retry}</Button>} />
      </div>
    );
  const ov = overview.value;
  const props: TabProps = { s, t: tierNames(s.lang, ov.settings.tiers), overview: ov, selection, select, checkpoints, refresh: refreshAll };
  const gpuChip = (gpu: number, holder: string | null) => {
    const job = holder ? ov.jobs.find((j) => j.id === holder) : undefined;
    return (
      <span className={`rl-gpu ${job ? "rl-gpu-busy" : ""}`} title={job ? `${s.kinds[job.kind]} · ${job.id}` : undefined}>
        <GlyphIcon d={ICONS.chip} size={ICON_SIZE.inlineGlyph} />
        {job ? s.top.gpuBusy(gpu, s.kinds[job.kind]) : s.top.gpuFree(gpu)}
      </span>
    );
  };

  return (
    <div className="rl-page">
      <header className="rl-top">
        <div className="rl-top-fields">
          <Select size="sm" label={s.top.run} value={selection.run ?? ""} onChange={(e) => select({ run: e.target.value || null, checkpoint: null })}>
            {runs.length === 0 ? <option value="">{s.top.noRun}</option> : null}
            {runs.map((run) => (
              <option key={run.id} value={run.id}>
                {run.source === "bundled" ? `${run.id} (${s.data.bundledRun})` : run.id}
              </option>
            ))}
          </Select>
          <Input size="sm" label={s.top.model} value="Qwen3.5-0.8B" readOnly />
          <Input size="sm" label={s.top.modelPath} value={ov.settings.baseModelPath} readOnly title={ov.settings.baseModelPath} />
          <Select size="sm" label={s.top.method} value={selection.method} onChange={(e) => select({ method: e.target.value === "lora" ? "lora" : "full" })}>
            <option value="full">{s.methods.full}</option>
            <option value="lora">{s.methods.lora}</option>
          </Select>
          <Select size="sm" label={s.top.checkpoint} value={selection.checkpoint ?? ""} onChange={(e) => select({ checkpoint: e.target.value || null })}>
            {checkpoints.length === 0 ? <option value="">{s.top.noCheckpoint}</option> : null}
            {checkpoints.map((c) => (
              <option key={c.name} value={c.name} disabled={!c.complete}>
                {c.name}
              </option>
            ))}
          </Select>
        </div>
        <div className="rl-top-side">
          {gpuChip(ov.settings.trainGpu, ov.gpus.train)}
          {gpuChip(ov.settings.serveGpu, ov.gpus.serve)}
          <IconButton label={s.app.settings} size="sm" onClick={() => setSettingsOpen(true)}>
            <GlyphIcon d={ICONS.gear} size={ICON_SIZE.iconButton} />
          </IconButton>
        </div>
      </header>
      <Preflight s={s} jobs={ov.jobs} onChange={refreshAll} />
      <Tabs
        items={TAB_KEYS.map((key) => ({ key, label: s.tabs[key] }))}
        active={tab}
        onChange={(key) => setTab(key)}
      />
      <main className="rl-main">
        {tab === "data" ? <DataTab {...props} /> : null}
        {tab === "train" ? <TrainTab {...props} /> : null}
        {tab === "evaluate" ? <EvalTab {...props} /> : null}
        {tab === "deploy" ? <DeployTab {...props} /> : null}
      </main>
      <SettingsDialog s={s} open={settingsOpen} onClose={() => setSettingsOpen(false)} onSaved={refreshAll} />
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
