/**
 * The launch page is the conversation. Say what to train and on which data: the Agent brings the
 * data into the datasets folder, registers it, picks the model and drafts the run, answering in a
 * few plain lines with the checklist of that run under them (./conversation.tsx,
 * ./checklist-card.tsx). Change any value there, or keep talking — follow-ups continue the same
 * conversation in the same Session, carrying the newest checklist as the user left it. 「确认并开始
 * 训练」 is the consent: the handler checks and starts the run (no model turn), and the turn says so
 * with a link to the run's task (./started-line.tsx). Only the newest checklist can be confirmed,
 * and each once; a change after that is a new run. New conversation starts over.
 *
 * Retrain (`?from=<run>`) opens here with a turn of its own and no Agent: the run's checklist
 * under a new name, confirmed the same way. Under the composer, one quiet line says what this
 * computer trains on, or what it is missing (./env-line.tsx). The work folder is behind the gear,
 * the task list one tab away (app.tsx).
 *
 * The conversation, the edits to the newest checklist, a Retrain's turn, the prompt and the AI
 * model picked are kept in this browser, so a reload or a trip to the task list loses nothing. A
 * conversation belongs to the work folder it began in: after the folder changes, a new one starts.
 */
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { Button, GlyphIcon, ICONS, Notice, Textarea } from "@prismshadow/penguin-ui";
import { ApiFailure, get, post, runPath } from "./api.js";
import { useAssist } from "./assist-panel.js";
import { ChecklistCard } from "./checklist-card.js";
import { cardModes } from "./checklist.js";
import type { CardTurn } from "./checklist.js";
import { DEFAULT_YAML } from "./config-form.js";
import { Conversation } from "./conversation.js";
import type { LocalTurn } from "./conversation.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { EnvLine } from "./env-line.js";
import { usePoll, useStored } from "./hooks.js";
import { cardValues, isCardState, openCard } from "./launch-state.js";
import type { CardState, CardValues } from "./launch-state.js";
import type { Place } from "./place.js";
import { loadSdk } from "./sdk.js";
import type { ChatModel } from "./sdk.js";
import { StartedLine } from "./started-line.js";
import type { Strings } from "./strings.js";
import type { AssistView, DraftWhy, EnvReport, LaunchDraft, Problem, RunStarted, RunSummary, StartedRun, ThreadTurn } from "./types.js";

/** A Retrain's turn: the run, its checklist, and the run it started once confirmed. */
interface RetrainTurn {
  run: string;
  draft: LaunchDraft;
  started: StartedRun | null;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isString = (v: unknown): v is string => typeof v === "string";
const isId = (v: unknown): v is string | null => v === null || typeof v === "string";
const isModel = (v: unknown): v is ChatModel | null => v === null || (isObject(v) && typeof v.provider === "string" && typeof v.modelId === "string" && typeof v.label === "string");
const isCard = (v: unknown): v is CardState | null => v === null || isCardState(v);
const isDraft = (v: unknown): v is LaunchDraft => isObject(v) && typeof v.yaml === "string" && typeof v.name === "string" && Array.isArray(v.gpus);
const isStarted = (v: unknown): v is StartedRun | null => v === null || (isObject(v) && typeof v.run === "string" && typeof v.at === "string" && (v.link === null || typeof v.link === "string"));
const isRetrain = (v: unknown): v is RetrainTurn | null => v === null || (isObject(v) && typeof v.run === "string" && isDraft(v.draft) && isStarted(v.started));

const startedNow = (res: RunStarted): StartedRun => ({ run: res.run.name, at: new Date().toISOString(), link: res.link });

export function LaunchView({
  s,
  env,
  runs,
  place,
  go,
  refreshEnv,
  onStarted,
  workDir,
  home,
}: {
  s: Strings;
  env: EnvReport | null;
  runs: RunSummary[];
  place: Extract<Place, { view: "new" }>;
  go: (place: Place) => void;
  refreshEnv: () => void;
  /** A run started from a checklist: the task list reads the runs again. */
  onStarted: () => void;
  /** The work folder in effect; null while it is being read. */
  workDir: string | null;
  home: string | null;
}) {
  const [prompt, setPrompt] = useStored<string>("lf-launch-prompt", () => "", isString);
  // The newest turn of the conversation, and the work folder the conversation began in.
  const [storedConfigureId, setConfigureId] = useStored<string | null>("lf-configure-assist", () => null, isId);
  const [configureFolder, setConfigureFolder] = useStored<string | null>("lf-configure-folder", () => null, isId);
  const configureId = storedConfigureId !== null && workDir !== null && configureFolder !== null && configureFolder !== workDir ? null : storedConfigureId;
  const [aiModel, setAiModel] = useStored<ChatModel | null>("lf-ai-model", () => null, isModel);
  // The newest checklist as the user edited it (its key says which draft it opened from).
  const [edited, setEdited] = useStored<CardState | null>("lf-card", () => null, isCard);
  const [retrain, setRetrain] = useStored<RetrainTurn | null>("lf-retrain", () => null, isRetrain);
  // Confirms this page made, shown at once while the thread is read again.
  const [confirmed, setConfirmed] = useState<Record<string, { started: StartedRun; draft: LaunchDraft }>>({});
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const composer = useRef<HTMLTextAreaElement | null>(null);
  const [catalogLoaded, refreshCatalog] = usePoll(() => get<DatasetCatalog>("/datasets"), 0, [env?.builtinDatasets ?? null, workDir]);
  const catalog = catalogLoaded.state === "ready" ? catalogLoaded.value : null;
  const taken = new Set(runs.map((r) => r.name));
  const freeGpu = env === null || env.gpus.length === 0 ? null : (env.gpus.find((g) => g.run === null && !g.external) ?? env.gpus[0]!).index;
  const fail = (e: unknown) => setNotice(s.actions.failed(e instanceof Error ? e.message : String(e)));

  // Retrain opens here with its own turn, once; the address then drops `from`.
  const opening = useRef<string | null>(null);
  useEffect(() => {
    if (place.from === null || opening.current === place.from) return;
    const run = place.from;
    opening.current = run;
    const done = () => {
      opening.current = null;
      go({ view: "new", from: null });
    };
    get<LaunchDraft>(runPath(run, "/retrain")).then(
      (draft) => {
        setConfigureId(null);
        setEdited(null);
        setConfirmed({});
        setRetrain({ run, draft, started: null });
        done();
      },
      (e) => {
        fail(e);
        done();
      },
    );
  }, [place.from]);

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

  // A turn that ends may have brought a dataset in: the picker reads the folder again.
  const configure = useAssist(configureId, () => {
    refreshCatalog();
    refreshThread();
  });
  const configuring = configure.result?.assist.status === "running";
  const [threadLoaded, refreshThread] = usePoll(
    () => (configureId === null ? Promise.resolve({ turns: [] as ThreadTurn[] }) : get<{ turns: ThreadTurn[] }>(`/assists/${encodeURIComponent(configureId)}/thread`)),
    configuring ? 3000 : 0,
    [configureId],
  );
  const read = configureId === null ? [] : threadLoaded.state === "ready" ? threadLoaded.value.turns : [];
  const turns = read.map((t) => (t.started === null && confirmed[t.id] !== undefined ? { ...t, ...confirmed[t.id]! } : t));
  const inThread = configureId !== null && turns.length > 0;
  const hasConversation = configureId !== null || retrain !== null;

  // Which card is the one to edit and confirm: the newest turn's (./checklist.ts).
  const retrainKey = retrain === null ? null : `retrain:${retrain.run}`;
  const cardTurns: CardTurn[] = [
    ...(retrain !== null && retrainKey !== null ? [{ key: retrainKey, status: "completed" as const, hasDraft: true, started: retrain.started !== null }] : []),
    ...turns.map((t) => ({ key: t.id, status: t.status, hasDraft: t.draft !== null, started: t.started !== null })),
  ];
  const modes = cardModes(cardTurns);
  const liveKey = [...modes.entries()].find(([, mode]) => mode === "live")?.[0] ?? null;
  const liveTurn = liveKey === null || liveKey === retrainKey ? undefined : turns.find((t) => t.id === liveKey);
  const liveDraft = liveKey === null ? null : liveKey === retrainKey ? (retrain?.draft ?? null) : (liveTurn?.draft ?? null);
  const liveCard = liveKey === null || liveDraft === null ? null : edited !== null && edited.key === liveKey ? edited : openCard(liveKey, liveDraft, freeGpu, liveTurn?.asked ?? []);
  const newestDraft = [...turns].reverse().find((t) => t.draft !== null)?.draft ?? retrain?.draft ?? null;

  const chooseModel = async () => {
    const sdk = await loadSdk();
    const picked = await sdk?.chooseChatModel(aiModel).catch(() => null);
    if (picked) setAiModel(picked);
  };

  const send = async () => {
    const request = prompt.trim();
    if (request === "") return;
    setAsking(true);
    setNotice(null);
    // The Agent starts from the newest checklist as the user left it, else the defaults.
    const base: CardValues = liveCard !== null ? cardValues(liveCard, taken) : (newestDraft ?? { yaml: DEFAULT_YAML, name: "", gpus: freeGpu !== null ? [freeGpu] : [] });
    try {
      const body = { kind: "configure", lang: s.lang, request, ...base, model: aiModel ?? undefined, follow: inThread ? configureId : undefined };
      const { assist } = await post<{ assist: AssistView }>("/assists", body);
      setConfigureId(assist.id);
      if (!inThread) setConfigureFolder(workDir);
      setPrompt("");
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
      void send();
    }
  };

  const newConversation = () => {
    setConfigureId(null);
    setRetrain(null);
    setEdited(null);
    setConfirmed({});
    setNotice(null);
  };

  const confirmTurn = (id: string) => async (values: CardValues) => {
    try {
      const res = await post<RunStarted>(`/assists/${encodeURIComponent(id)}/confirm`, values);
      setConfirmed((prev) => ({ ...prev, [id]: { started: startedNow(res), draft: values } }));
      onStarted();
      setEdited(null);
    } catch (e) {
      // Already started (another tab, a double click): the thread says by which run.
      if (e instanceof ApiFailure && e.code === "already_started") return;
      throw e;
    } finally {
      refreshThread();
    }
  };

  const confirmRetrain = async (values: CardValues) => {
    const res = await post<RunStarted>("/runs", values);
    setRetrain((prev) => (prev === null ? prev : { ...prev, draft: values, started: startedNow(res) }));
    onStarted();
    setEdited(null);
  };

  const card = (key: string, draft: LaunchDraft, o: { why: DraftWhy; suggested?: LaunchDraft | null; estimate: string | null; modelCached?: boolean | null; problems: Problem[]; started: StartedRun | null }, onConfirm: (values: CardValues) => Promise<void>) => {
    const mode = modes.get(key) ?? "older";
    return (
      <>
        <ChecklistCard
          key={key}
          s={s}
          mode={mode}
          draft={draft}
          state={mode === "live" && liveCard !== null ? liveCard : undefined}
          onEdit={setEdited}
          why={o.why}
          suggested={o.suggested}
          estimate={o.estimate}
          modelCached={o.modelCached ?? null}
          problems={o.problems}
          catalog={catalog}
          onCatalogChanged={refreshCatalog}
          gpus={env?.gpus ?? []}
          env={env}
          taken={taken}
          home={home}
          onConfirm={onConfirm}
          onKeepChanging={() => composer.current?.focus()}
        />
        {o.started !== null ? <StartedLine s={s} run={o.started.run} link={o.started.link} go={go} /> : null}
      </>
    );
  };

  const local: LocalTurn | null =
    retrain === null || retrainKey === null
      ? null
      : {
          key: retrainKey,
          request: s.launch.retrainLine(retrain.run),
          body: card(retrainKey, retrain.draft, { why: {}, estimate: null, problems: [], started: retrain.started }, confirmRetrain),
        };

  return (
    <div className="lf-launch">
      <header className="lf-launch-head">
        <h1 className="lf-h1">{s.launch.heading}</h1>
        <p className="lf-muted lf-note">{s.launch.sub}</p>
      </header>
      <Conversation
        s={s}
        turns={turns}
        live={configure.steps}
        working={configure}
        onStop={() => void configure.stop()}
        local={local}
        below={(turn) => (turn.draft !== null ? card(turn.id, turn.draft, turn, confirmTurn(turn.id)) : null)}
      />
      <div className="lf-composer">
        <Textarea
          ref={composer}
          aria-label={s.launch.promptLabel}
          rows={hasConversation ? 2 : 4}
          value={prompt}
          placeholder={hasConversation ? s.launch.followUpPlaceholder : s.launch.promptPlaceholder}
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
          {hasConversation ? (
            <Button variant="ghost" disabled={configuring} onClick={newConversation} leading={<GlyphIcon d={ICONS.messagePlus} />}>
              {s.launch.newChat}
            </Button>
          ) : null}
          <Button variant="secondary" loading={asking} disabled={prompt.trim() === "" || configuring} onClick={() => void send()} leading={<GlyphIcon d={ICONS.paperPlane} />}>
            {s.launch.send}
          </Button>
        </div>
        <EnvLine s={s} env={env} refreshEnv={refreshEnv} model={aiModel} />
      </div>
      {!hasConversation && prompt.trim() === "" ? (
        <div className="lf-examples">
          {s.launch.examples.map((ex) => (
            <button key={ex} type="button" className="lf-example" onClick={() => setPrompt(ex)}>
              {ex}
            </button>
          ))}
        </div>
      ) : null}
      {notice !== null ? (
        <Notice tone="danger" variant="inline">
          {notice}
        </Notice>
      ) : null}
    </div>
  );
}
