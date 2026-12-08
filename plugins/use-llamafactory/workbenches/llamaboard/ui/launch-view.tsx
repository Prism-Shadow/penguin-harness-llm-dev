/**
 * The launch page. A conversation with the Agent is the page: say what to train and on which
 * data, and 「AI 帮我配置」 sends it — the Agent brings the data into the datasets folder,
 * registers it and fills the plan, answering with a short summary of what it did (the fields it
 * changed carry a mark). Follow-ups continue the same conversation, in the same Session, while
 * the steps the Agent takes show live (./conversation.tsx). Under it, the plan — the decisions
 * that matter, each a card with its own editor — and right after, always in view, 「开始训练」
 * with whatever stands in its way. 「更多参数」 holds the rest and the YAML. Start checks, writes
 * and starts the run, then opens the task list with it picked out; Retrain and an AI fix open
 * here prefilled.
 *
 * The draft, the prompt, the conversation and the AI model picked are kept in this browser, so a
 * reload or a trip to the task list loses nothing; which AI drafts were taken is kept with the
 * draft, so none fills the form twice (./launch-state.ts). A conversation belongs to the work
 * folder it began in: after the folder changes, a new one starts.
 */
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { GlyphIcon, ICONS, Button, Notice, Textarea } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post, runPath } from "./api.js";
import { AssistPanel, AssistSummary, useAssist } from "./assist-panel.js";
import type { AssistResult } from "./assist-panel.js";
import { Conversation } from "./conversation.js";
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
import type { AssistView, EnvReport, LaunchDraft, Problem, RunSummary, ThreadTurn } from "./types.js";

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
  workDir,
  home,
}: {
  s: Strings;
  env: EnvReport | null;
  runs: RunSummary[];
  place: Extract<Place, { view: "new" }>;
  go: (place: Place) => void;
  refreshEnv: () => void;
  /** The work folder in effect; null while it is being read. */
  workDir: string | null;
  home: string | null;
}) {
  const [state, setState] = useStored<LaunchState>("lf-launch-state", () => freshState(), isLaunchState);
  const [prompt, setPrompt] = useStored<string>("lf-launch-prompt", () => "", isString);
  // The newest turn of the conversation, and the work folder the conversation began in.
  const [storedConfigureId, setConfigureId] = useStored<string | null>("lf-configure-assist", () => null, isId);
  const [configureFolder, setConfigureFolder] = useStored<string | null>("lf-configure-folder", () => null, isId);
  const configureId = storedConfigureId !== null && workDir !== null && configureFolder !== null && configureFolder !== workDir ? null : storedConfigureId;
  const [prepareId, setPrepareId] = useStored<string | null>("lf-prepare-assist", () => null, isId);
  const [aiModel, setAiModel] = useStored<ChatModel | null>("lf-ai-model", () => null, isModel);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problem[]>([]);
  const [starting, setStarting] = useState(false);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [catalogLoaded, refreshCatalog] = usePoll(() => get<DatasetCatalog>("/datasets"), 0, [env?.builtinDatasets ?? null, workDir]);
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

  // The handler's check of what would start, a moment after each change — of the form, or of the
  // machine (an image check that finishes changes what the demo data may do).
  useEffect(() => {
    const t = setTimeout(() => {
      post<{ problems: Problem[] }>("/config/check", { yaml: state.yaml, name, gpus: state.gpus }).then(
        (r) => setProblems(r.problems.filter((p) => p.code !== "not_ready")),
        () => undefined,
      );
    }, 400);
    return () => clearTimeout(t);
  }, [state.yaml, name, state.gpus.join(","), env?.ready ?? null, env?.builtinDatasets ?? null]);

  // A turn that ends with a draft fills the plan — once (launch-state.ts); the Agent may have
  // brought in a dataset too, so the picker reads the folder again.
  const configure = useAssist(configureId, (r) => {
    if (r.assist.status === "completed" && r.draft !== null) setState((prev) => takeDraft(prev, r.draft!, { kind: "ai", assist: r.assist.id }));
    refreshCatalog();
    refreshThread();
  });
  const prepare = useAssist(prepareId, () => refreshEnv());
  const configuring = configure.result?.assist.status === "running";
  const [threadLoaded, refreshThread] = usePoll(
    () => (configureId === null ? Promise.resolve({ turns: [] as ThreadTurn[] }) : get<{ turns: ThreadTurn[] }>(`/assists/${encodeURIComponent(configureId)}/thread`)),
    configuring ? 3000 : 0,
    [configureId],
  );
  const turns = configureId === null ? [] : threadLoaded.state === "ready" ? threadLoaded.value.turns : [];
  const inThread = configureId !== null && turns.length > 0;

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
          ? { kind, lang: s.lang, request: prompt, yaml: state.yaml, name, gpus: state.gpus, model: aiModel ?? undefined, follow: inThread ? configureId : undefined }
          : { kind, lang: s.lang, model: aiModel ?? undefined };
      const { assist } = await post<{ assist: AssistView }>("/assists", body);
      if (kind === "configure") {
        setConfigureId(assist.id);
        if (!inThread) setConfigureFolder(workDir);
        setPrompt("");
      } else setPrepareId(assist.id);
    } catch (e) {
      if (e instanceof ApiFailure && e.code === "assist_running") setNotice(s.assist.busy);
      else if (e instanceof ApiFailure && e.code === "no_such_assist") {
        // The conversation is gone (a reset state, another folder): the next message starts a new one.
        setConfigureId(null);
        fail(e);
      } else fail(e);
    } finally {
      setAsking(false);
    }
  };

  // Ctrl+Enter (⌘+Enter) sends, as in a chat.
  const onPromptKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && prompt.trim() !== "" && !configuring && !asking) {
      e.preventDefault();
      void askAi("configure");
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

  const origin = state.origin;
  const originNote =
    origin?.kind === "run" ? s.launch.fromRun(origin.run) : origin?.kind === "fix" ? s.launch.fromDraft : origin?.kind === "ai" ? s.launch.fromAi : null;

  return (
    <div className="lf-launch">
      <section className="lf-hero">
        <h1 className="lf-h1">{s.launch.heading}</h1>
        <p className="lf-muted lf-note">{s.launch.sub}</p>
        <Conversation s={s} turns={turns} live={configure.steps} last={configure.result} onStop={() => void configure.stop()} />
        <div className="lf-prompt">
          <Textarea
            aria-label={s.launch.promptLabel}
            rows={inThread ? 2 : 4}
            value={prompt}
            placeholder={inThread ? s.launch.followUpPlaceholder : s.launch.promptPlaceholder}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={onPromptKey}
          />
          <div className="lf-prompt-actions">
            <button type="button" className="lf-model-chip" data-tooltip={s.launch.aiModel} onClick={() => void chooseModel()}>
              <GlyphIcon d={ICONS.sparkle} />
              <span>{aiModel?.label ?? defaultModel ?? s.launch.defaultModel}</span>
              <GlyphIcon d={ICONS.chevronDown} />
            </button>
            <span className="lf-grow" />
            {configureId !== null ? (
              <Button variant="ghost" disabled={configuring} onClick={() => setConfigureId(null)} leading={<GlyphIcon d={ICONS.messagePlus} />}>
                {s.launch.newChat}
              </Button>
            ) : null}
            <Button
              variant="secondary"
              loading={asking}
              disabled={prompt.trim() === "" || configuring}
              onClick={() => void askAi("configure")}
              leading={<GlyphIcon d={inThread ? ICONS.paperPlane : ICONS.sparkles} />}
            >
              {inThread ? s.launch.send : s.launch.aiConfigure}
            </Button>
          </div>
        </div>
        {configureId === null && prompt.trim() === "" ? (
          <div className="lf-examples">
            {s.launch.examples.map((ex) => (
              <button key={ex} type="button" className="lf-example" onClick={() => setPrompt(ex)}>
                {ex}
              </button>
            ))}
          </div>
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
        <PlanSummary s={s} state={state} edit={edit} catalog={catalog} gpus={env?.gpus ?? []} name={name} home={home} onUploaded={refreshCatalog} />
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
