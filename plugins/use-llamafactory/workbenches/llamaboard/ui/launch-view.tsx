/**
 * The launch page: a prompt box where the user says what to train and 「AI 帮我配置」 fills the
 * form from it; the form itself, always showing what will run; the YAML under Advanced; the
 * environment line; and 「开始训练」, which the handler checks, writes and starts — then the task
 * list opens with the new run picked out. Retrain and an AI fix open here prefilled.
 *
 * The unsent draft, the prompt and the AI model picked are kept in this browser, so a reload or a
 * trip to the task list loses nothing.
 */
import { useEffect, useRef, useState } from "react";
import { Button, CollapsibleSection, GlyphIcon, ICONS, Notice, Textarea } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post, runPath } from "./api.js";
import { AssistPanel, useAssist } from "./assist-panel.js";
import type { AssistResult } from "./assist-panel.js";
import { ConfigFields } from "./config-fields.js";
import type { Draft } from "./config-fields.js";
import { DEFAULT_YAML, readForm } from "./config-form.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { EnvLine } from "./env-line.js";
import { usePoll, useStored } from "./hooks.js";
import type { Place } from "./place.js";
import { loadSdk } from "./sdk.js";
import type { ChatModel } from "./sdk.js";
import type { Strings } from "./strings.js";
import type { AssistView, EnvReport, LaunchDraft, Problem, RunSummary } from "./types.js";

type Origin = { kind: "run"; run: string } | { kind: "ai" } | { kind: "fix" } | null;
interface StoredDraft extends Draft {
  origin: Origin;
}

const RUN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isDraft = (v: unknown): v is StoredDraft =>
  isObject(v) && typeof v.yaml === "string" && typeof v.name === "string" && typeof v.nameAuto === "boolean" && Array.isArray(v.gpus) && typeof v.templateManual === "boolean";
const isString = (v: unknown): v is string => typeof v === "string";
const isId = (v: unknown): v is string | null => v === null || typeof v === "string";
const isModel = (v: unknown): v is ChatModel | null => v === null || (isObject(v) && typeof v.provider === "string" && typeof v.modelId === "string" && typeof v.label === "string");

const freshDraft = (): StoredDraft => ({ yaml: DEFAULT_YAML, name: "", nameAuto: true, gpus: [], templateManual: false, origin: null });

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
  const [draft, setDraft] = useStored<StoredDraft>("lf-launch-draft", freshDraft, isDraft);
  const [prompt, setPrompt] = useStored<string>("lf-launch-prompt", () => "", isString);
  const [configureId, setConfigureId] = useStored<string | null>("lf-configure-assist", () => null, isId);
  const [prepareId, setPrepareId] = useStored<string | null>("lf-prepare-assist", () => null, isId);
  // The AI draft already taken into the form: it fills the form once, not on every visit.
  const [appliedId, setAppliedId] = useStored<string | null>("lf-configure-applied", () => null, isId);
  const [aiModel, setAiModel] = useStored<ChatModel | null>("lf-ai-model", () => null, isModel);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [problems, setProblems] = useState<Problem[]>([]);
  const [starting, setStarting] = useState(false);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState<{ tone: "danger" | "success"; text: string } | null>(null);
  const [catalogLoaded, refreshCatalog] = usePoll(() => get<DatasetCatalog>("/datasets"), 0, [env?.builtinDatasets ?? null]);
  const catalog = catalogLoaded.state === "ready" ? catalogLoaded.value : null;
  const taken = new Set(runs.map((r) => r.name));
  const name = draft.nameAuto ? suggestName(draft.yaml, taken) : draft.name;

  // Retrain (`?from=`) and an AI fix (`?draft=`) open here prefilled, once; the address then drops them.
  const opened = useRef<string | null>(null);
  useEffect(() => {
    const key = place.from !== null ? `from:${place.from}` : place.draft !== null ? `draft:${place.draft}` : null;
    if (key === null || opened.current === key) return;
    opened.current = key;
    const take = (d: LaunchDraft, origin: Origin) => {
      setDraft((prev) => ({
        yaml: d.yaml,
        name: d.name,
        nameAuto: d.name === "",
        gpus: d.gpus.length > 0 ? d.gpus : prev.gpus,
        templateManual: true,
        origin,
      }));
      go({ view: "new", from: null, draft: null });
    };
    if (place.from !== null) {
      const run = place.from;
      get<LaunchDraft>(runPath(run, "/retrain")).then(
        (d) => take(d, { kind: "run", run }),
        (e: unknown) => setNotice({ tone: "danger", text: s.actions.failed(e instanceof Error ? e.message : String(e)) }),
      );
    } else if (place.draft !== null) {
      get<AssistResult>(`/assists/${encodeURIComponent(place.draft)}`).then(
        (r) => (r.draft !== null ? take(r.draft, { kind: "fix" }) : setNotice({ tone: "danger", text: s.failure.noDraft })),
        (e: unknown) => setNotice({ tone: "danger", text: s.actions.failed(e instanceof Error ? e.message : String(e)) }),
      );
    }
  }, [place.from, place.draft]);

  // A first visit picks the first free GPU.
  useEffect(() => {
    if (env === null || draft.gpus.length > 0 || env.gpus.length === 0) return;
    const free = env.gpus.find((g) => g.run === null && !g.external) ?? env.gpus[0]!;
    setDraft((d) => (d.gpus.length > 0 ? d : { ...d, gpus: [free.index] }));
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
      post<{ problems: Problem[] }>("/config/check", { yaml: draft.yaml, name, gpus: draft.gpus }).then(
        (r) => setProblems(r.problems),
        () => undefined,
      );
    }, 400);
    return () => clearTimeout(t);
  }, [draft.yaml, name, draft.gpus.join(",")]);

  const configure = useAssist(configureId, (r) => {
    if (r.assist.status !== "completed" || r.draft === null || r.assist.id === appliedId) return;
    setAppliedId(r.assist.id);
    const d = r.draft;
    setDraft((prev) => ({
      yaml: d.yaml,
      name: d.name,
      nameAuto: d.name === "",
      gpus: d.gpus.length > 0 ? d.gpus : prev.gpus,
      templateManual: true,
      origin: { kind: "ai" },
    }));
    setNotice({ tone: "success", text: s.assist.applied });
  });
  const prepareDone = () => {
    refreshEnv();
  };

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
          ? { kind, lang: s.lang, request: prompt, yaml: draft.yaml, name, gpus: draft.gpus, model: aiModel ?? undefined }
          : { kind, lang: s.lang, model: aiModel ?? undefined };
      const { assist } = await post<{ assist: AssistView }>("/assists", body);
      if (kind === "configure") setConfigureId(assist.id);
      else setPrepareId(assist.id);
    } catch (e) {
      setNotice({ tone: "danger", text: s.actions.failed(e instanceof Error ? e.message : String(e)) });
    } finally {
      setAsking(false);
    }
  };

  const start = async () => {
    setStarting(true);
    setNotice(null);
    try {
      await post("/runs", { name, yaml: draft.yaml, gpus: draft.gpus });
      setDraft((d) => ({ ...d, name: "", nameAuto: true, origin: null }));
      go({ view: "tasks", sel: name });
    } catch (e) {
      if (e instanceof ApiFailure && e.problems.length > 0) setProblems(e.problems);
      else setNotice({ tone: "danger", text: s.actions.failed(e instanceof Error ? e.message : String(e)) });
    } finally {
      setStarting(false);
    }
  };

  const configuring = configure.result?.assist.status === "running";
  const blocking = problems.filter((p) => p.code !== "not_ready");
  const canStart = env?.ready === true && blocking.length === 0 && !starting;

  return (
    <div className="lf-launch">
      <section className="lf-hero">
        <h1 className="lf-h1">{s.launch.heading}</h1>
        <p className="lf-muted">{s.launch.sub}</p>
        <Textarea aria-label={s.launch.promptLabel} rows={3} value={prompt} placeholder={s.launch.promptPlaceholder} onChange={(e) => setPrompt(e.target.value)} />
        <div className="lf-hero-actions">
          <button type="button" className="lf-model-chip" data-tooltip={s.launch.aiModel} onClick={() => void chooseModel()}>
            <GlyphIcon d={ICONS.sparkle} />
            <span>{aiModel?.label ?? defaultModel ?? s.launch.defaultModel}</span>
            <GlyphIcon d={ICONS.chevronDown} />
          </button>
          <span className="lf-grow" />
          <Button
            variant="secondary"
            loading={asking}
            disabled={prompt.trim() === "" || configuring}
            onClick={() => void askAi("configure")}
            leading={<GlyphIcon d={ICONS.sparkles} />}
          >
            {s.launch.aiConfigure}
          </Button>
        </div>
        {configureId !== null ? <AssistPanel s={s} state={configure} /> : null}
      </section>

      <section className="lf-config">
        <div className="lf-section-head">
          <h2 className="lf-h2">{s.launch.formTitle}</h2>
          {draft.origin !== null ? <span className="lf-muted">{draft.origin.kind === "run" ? s.launch.fromRun(draft.origin.run) : draft.origin.kind === "fix" ? s.launch.fromDraft : s.launch.fromAi}</span> : null}
          <span className="lf-grow" />
          <Button size="sm" variant="ghost" onClick={() => setDraft(() => ({ ...freshDraft(), gpus: draft.gpus }))} leading={<GlyphIcon d={ICONS.rotateCcw} />}>
            {s.launch.reset}
          </Button>
        </div>
        <ConfigFields
          s={s}
          draft={draft}
          setDraft={(fn) => setDraft((d) => ({ ...d, ...fn(d) }))}
          catalog={catalog}
          gpus={env?.gpus ?? []}
          suggestedName={name}
          onUploaded={refreshCatalog}
        />
        <CollapsibleSection title={s.launch.advanced} defaultOpen={false}>
          <div className="lf-stack-tight">
            <p className="lf-muted lf-note">{s.launch.advancedHint}</p>
            <Textarea
              aria-label={s.launch.advanced}
              mono
              rows={22}
              spellCheck={false}
              value={draft.yaml}
              onChange={(e) => {
                const yaml = e.target.value;
                setDraft((d) => ({ ...d, yaml }));
              }}
            />
          </div>
        </CollapsibleSection>
      </section>

      <footer className="lf-launch-foot">
        <EnvLine s={s} env={env} prepareId={prepareId} onPrepare={() => void askAi("prepare")} onPrepared={prepareDone} />
        {blocking.length > 0 ? (
          <div className="lf-problems" role="status">
            <span className="lf-muted">{s.launch.checkFirst}</span>
            <ul>
              {blocking.map((p, i) => (
                <li key={`${p.code}-${p.key ?? ""}-${p.line ?? i}`}>{s.problem(p)}</li>
              ))}
            </ul>
          </div>
        ) : null}
        {notice !== null ? (
          <Notice tone={notice.tone} variant="inline">
            {notice.text}
          </Notice>
        ) : null}
        <div className="lf-start-row">
          <Button variant="primary" disabled={!canStart} loading={starting} loadingLabel={s.launch.starting} onClick={() => void start()} leading={<GlyphIcon d={ICONS.play} />}>
            {s.launch.start}
          </Button>
        </div>
      </footer>
    </div>
  );
}
