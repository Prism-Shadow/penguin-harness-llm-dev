/**
 * The launch page. The prompt is the page: say what to train and 「AI 帮我配置」 fills the plan,
 * answering with a short summary of what it chose and why (the fields it changed carry a mark).
 * Under it, the plan — the decisions that matter, each a card with its own editor — and right
 * after, always in view, 「开始训练」 with whatever stands in its way. 「更多参数」 holds the rest
 * and the YAML. Start checks, writes and starts the run, then opens the task list with it picked
 * out; Retrain and an AI fix open here prefilled.
 *
 * The draft, the prompt and the AI model picked are kept in this browser, so a reload or a trip
 * to the task list loses nothing; which AI drafts were taken is kept with the draft, so none
 * fills the form twice (./launch-state.ts).
 */
import { useEffect, useRef, useState } from "react";
import { GlyphIcon, ICONS, Button, Notice, Textarea } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post, runPath } from "./api.js";
import { AssistPanel, AssistSummary, useAssist } from "./assist-panel.js";
import type { AssistResult } from "./assist-panel.js";
import { readForm } from "./config-form.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { usePoll, useStored } from "./hooks.js";
import { editState, freshState, isLaunchState, resetState, takeDraft } from "./launch-state.js";
import type { LaunchState, Origin } from "./launch-state.js";
import { MoreSettings } from "./more-settings.js";
import type { Place } from "./place.js";
import { PlanSummary } from "./plan-summary.js";
import type { Edit } from "./plan-summary.js";
import { loadSdk } from "./sdk.js";
import type { ChatModel } from "./sdk.js";
import { StartBar } from "./start-bar.js";
import type { Strings } from "./strings.js";
import type { AssistView, EnvReport, LaunchDraft, Problem, RunSummary } from "./types.js";

const RUN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isString = (v: unknown): v is string => typeof v === "string";
const isId = (v: unknown): v is string | null => v === null || typeof v === "string";
const isModel = (v: unknown): v is ChatModel | null => v === null || (isObject(v) && typeof v.provider === "string" && typeof v.modelId === "string" && typeof v.label === "string");

/** `qwen3.5-0.8b-lora`, made free against the runs there are. */
function suggestName(yaml: string, taken: ReadonlySet<string>): string {
  const f = readForm(yaml);
  const tail = (f.model.split("/").pop() ?? "run").toLowerCase();
  const raw = `${tail}-${f.method === "full" ? "full" : "lora"}`.replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "");
  const base = RUN_NAME.test(raw) ? raw.slice(0, 100) : "run";
  if (!taken.has(base)) return base;
  for (let n = 2; ; n++) if (!taken.has(`${base}-${n}`)) return `${base}-${n}`;
}

export function LaunchView({
  s,
  env,
  runs,
  place,
  go,
  refreshEnv,
}: {
  s: Strings;
  env: EnvReport | null;
  runs: RunSummary[];
  place: Extract<Place, { view: "new" }>;
  go: (place: Place) => void;
  refreshEnv: () => void;
}) {
  const [state, setState] = useStored<LaunchState>("lf-launch-state", () => freshState(), isLaunchState);
  const [prompt, setPrompt] = useStored<string>("lf-launch-prompt", () => "", isString);
  const [configureId, setConfigureId] = useStored<string | null>("lf-configure-assist", () => null, isId);
  const [prepareId, setPrepareId] = useStored<string | null>("lf-prepare-assist", () => null, isId);
  const [aiModel, setAiModel] = useStored<ChatModel | null>("lf-ai-model", () => null, isModel);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problem[]>([]);
  const [starting, setStarting] = useState(false);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [catalogLoaded, refreshCatalog] = usePoll(() => get<DatasetCatalog>("/datasets"), 0, [env?.builtinDatasets ?? null]);
  const catalog = catalogLoaded.state === "ready" ? catalogLoaded.value : null;
  const taken = new Set(runs.map((r) => r.name));
  const name = state.nameAuto ? suggestName(state.yaml, taken) : state.name;
  const edit: Edit = (patch) => setState((prev) => editState(prev, patch));
  const fail = (e: unknown) => setNotice(s.actions.failed(e instanceof Error ? e.message : String(e)));

  // Retrain (`?from=`) and an AI fix (`?draft=`) open here prefilled, once; the address then drops
  // them. Either supersedes the configure assist on screen: its draft must not fill the form later.
  const opened = useRef<string | null>(null);
  useEffect(() => {
    const key = place.from !== null ? `from:${place.from}` : place.draft !== null ? `draft:${place.draft}` : null;
    if (key === null || opened.current === key) return;
    opened.current = key;
    const take = (d: LaunchDraft, origin: Origin) => {
      setState((prev) => takeDraft(prev, d, origin, configureId));
      setConfigureId(null);
      go({ view: "new", from: null, draft: null });
    };
    if (place.from !== null) {
      const run = place.from;
      get<LaunchDraft>(runPath(run, "/retrain")).then((d) => take(d, { kind: "run", run }), fail);
    } else if (place.draft !== null) {
      const assist = place.draft;
      get<AssistResult>(`/assists/${encodeURIComponent(assist)}`).then(
        (r) => (r.draft !== null ? take(r.draft, { kind: "fix", assist }) : setNotice(s.failure.noDraft)),
        fail,
      );
    }
  }, [place.from, place.draft]);

  // A first visit picks the first free GPU.
  useEffect(() => {
    if (env === null || state.gpus.length > 0 || env.gpus.length === 0) return;
    const free = env.gpus.find((g) => g.run === null && !g.external) ?? env.gpus[0]!;
    setState((prev) => (prev.gpus.length > 0 ? prev : { ...prev, gpus: [free.index] }));
  }, [env]);

  // The AI model's name, as the app calls it.
  useEffect(() => {
    let live = true;
    void loadSdk().then((sdk) =>
      sdk
        ?.getChatModel(aiModel)
        .then((m) => live && setDefaultModel(m?.label ?? null))
        .catch(() => undefined),
    );
    return () => {
      live = false;
    };
  }, [aiModel]);

  // The handler's check of what would start, a moment after each change.
  useEffect(() => {
    const t = setTimeout(() => {
      post<{ problems: Problem[] }>("/config/check", { yaml: state.yaml, name, gpus: state.gpus }).then(
        (r) => setProblems(r.problems.filter((p) => p.code !== "not_ready")),
        () => undefined,
      );
    }, 400);
    return () => clearTimeout(t);
  }, [state.yaml, name, state.gpus.join(",")]);

  // A configure assist that ends with a draft fills the plan — once (launch-state.ts).
  const configure = useAssist(configureId, (r) => {
    if (r.assist.status === "completed" && r.draft !== null) setState((prev) => takeDraft(prev, r.draft!, { kind: "ai", assist: r.assist.id }));
  });
  const prepare = useAssist(prepareId, () => refreshEnv());

  const chooseModel = async () => {
    const sdk = await loadSdk();
    const picked = await sdk?.chooseChatModel(aiModel).catch(() => null);
    if (picked) setAiModel(picked);
  };

  const askAi = async (kind: "configure" | "prepare") => {
    setAsking(true);
    setNotice(null);
    try {
      const body =
        kind === "configure"
          ? { kind, lang: s.lang, request: prompt, yaml: state.yaml, name, gpus: state.gpus, model: aiModel ?? undefined }
          : { kind, lang: s.lang, model: aiModel ?? undefined };
      const { assist } = await post<{ assist: AssistView }>("/assists", body);
      if (kind === "configure") setConfigureId(assist.id);
      else setPrepareId(assist.id);
    } catch (e) {
      fail(e);
    } finally {
      setAsking(false);
    }
  };

  const start = async () => {
    setStarting(true);
    setNotice(null);
    try {
      await post("/runs", { name, yaml: state.yaml, gpus: state.gpus });
      setState((prev) => ({ ...prev, name: "", nameAuto: true, origin: null, marks: [] }));
      setConfigureId(null);
      go({ view: "tasks", sel: name });
    } catch (e) {
      if (e instanceof ApiFailure && e.problems.length > 0) setProblems(e.problems.filter((p) => p.code !== "not_ready"));
      else fail(e);
    } finally {
      setStarting(false);
    }
  };

  const configuring = configure.result?.assist.status === "running";
  const origin = state.origin;
  // The configure result shows while it runs, when it failed, and while its draft is the plan.
  const showConfigure =
    configureId !== null &&
    configure.result !== null &&
    configure.result.assist.id === configureId &&
    (configure.result.assist.status !== "completed" || configure.result.draft === null || (origin?.kind === "ai" && origin.assist === configureId));
  const originNote =
    origin?.kind === "run" ? s.launch.fromRun(origin.run) : origin?.kind === "fix" ? s.launch.fromDraft : origin?.kind === "ai" ? s.launch.fromAi : null;

  return (
    <div className="lf-launch">
      <section className="lf-hero">
        <h1 className="lf-h1">{s.launch.heading}</h1>
        <p className="lf-muted lf-note">{s.launch.sub}</p>
        <div className="lf-prompt">
          <Textarea aria-label={s.launch.promptLabel} rows={4} value={prompt} placeholder={s.launch.promptPlaceholder} onChange={(e) => setPrompt(e.target.value)} />
          <div className="lf-prompt-actions">
            <button type="button" className="lf-model-chip" data-tooltip={s.launch.aiModel} onClick={() => void chooseModel()}>
              <GlyphIcon d={ICONS.sparkle} />
              <span>{aiModel?.label ?? defaultModel ?? s.launch.defaultModel}</span>
              <GlyphIcon d={ICONS.chevronDown} />
            </button>
            <span className="lf-grow" />
            <Button variant="secondary" loading={asking} disabled={prompt.trim() === "" || configuring} onClick={() => void askAi("configure")} leading={<GlyphIcon d={ICONS.sparkles} />}>
              {s.launch.aiConfigure}
            </Button>
          </div>
        </div>
        {showConfigure ? (
          <AssistPanel
            s={s}
            state={configure}
            working={s.assist.configuring}
            done={(r) => (
              <AssistSummary text={r.summary ?? (r.draft !== null ? s.assist.noSummary : s.failure.noDraft)}>
                {r.problems.length > 0 ? (
                  <p className="lf-muted lf-note">
                    {s.assist.problems} {r.problems.map((p) => s.problem(p)).join(" ")}
                  </p>
                ) : null}
              </AssistSummary>
            )}
          />
        ) : null}
      </section>

      <section className="lf-plan-section" aria-label={s.launch.formTitle}>
        {originNote !== null ? (
          <div className="lf-plan-head">
            <span className="lf-muted">{originNote}</span>
            <Button size="sm" variant="ghost" onClick={() => setState((prev) => resetState(prev))} leading={<GlyphIcon d={ICONS.rotateCcw} />}>
              {s.launch.reset}
            </Button>
          </div>
        ) : null}
        <PlanSummary s={s} state={state} edit={edit} catalog={catalog} gpus={env?.gpus ?? []} name={name} onUploaded={refreshCatalog} />
        <StartBar
          s={s}
          env={env}
          problems={problems}
          starting={starting}
          preparing={prepare.result?.assist.status === "running"}
          onStart={() => void start()}
          onPrepare={() => void askAi("prepare")}
        />
        {prepareId !== null ? (
          <AssistPanel s={s} state={prepare} working={s.assist.preparing} done={(r) => (r.assist.answer ? <AssistSummary text={r.assist.answer} /> : null)} />
        ) : null}
        {notice !== null ? (
          <Notice tone="danger" variant="inline">
            {notice}
          </Notice>
        ) : null}
      </section>

      <MoreSettings s={s} state={state} edit={edit} />
    </div>
  );
}
