/**
 * The checklist of a run, inside the turn that drafted it: under an AI turn's summary, under a
 * Retrain, under 「让 AI 看看」's cause. One row per decision — model, dataset with its rows,
 * method, learning rate, length, LoRA rank with its alpha, batch × accumulation, GPU, run name,
 * the estimated time (labelled the AI's estimate) — each with its value, the Agent's one line of
 * why under it and, while the card is live, a control to change it in place. A learning rate far
 * from the method's usual one gets a hint under it (./checklist.ts rateHint). A row the user changed from the Agent's checklist says what
 * changed instead of the Agent's reason, while edited and once its run started. The full YAML
 * sits behind the Advanced fold, one config with the rows. 「确认并开始训练」 is the user's
 * consent: it sends the values as they stand and the handler starts the run; 「继续修改」 goes
 * back to the composer.
 *
 * Every edit goes through the form helpers (./launch-state.ts, ./config-form.ts) and, a moment
 * later, the handler's own check (`POST /config/check`). Each problem shows on its row; one no row
 * owns shows under the rows (./checklist.ts). Confirm is off while anything is wrong, while this
 * computer cannot start runs, and while it is starting.
 *
 * It follows the look of A2UI's form block — a bordered card inside the message, compact rows, a
 * muted line under each — but is not `FormBlock`, whose contract does not fit a confirm that
 * launches: it answers into the composer as "label: answer" text, holds at most six fields, and
 * has no read-only rows, no fold and no per-field errors from a server.
 *
 * Read-only — a card whose run started, or an older one the conversation moved past — it shows the
 * values as text; an older one is folded to one line until opened.
 */
import { useEffect, useId, useState } from "react";
import type { ReactNode } from "react";
import { Button, Card, Fold, GlyphIcon, ICONS, Input, Notice, NumberInput, Segmented, Textarea } from "@prismshadow/penguin-ui";
import { ApiFailure, post } from "./api.js";
import { changedRows, numberIssues, rateHint, rowOf, rowsFor, staleReasons, WHY_OF } from "./checklist.js";
import type { CardMode, RowKey } from "./checklist.js";
import { BUILTIN_TOKEN, DATASETS_TOKEN, readForm } from "./config-form.js";
import type { Field, FormValues } from "./config-form.js";
import { DatasetField } from "./dataset-field.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { DASH } from "./format.js";
import { GpuField } from "./gpu-field.js";
import { cardValues, editField, editGpus, editName, editYaml } from "./launch-state.js";
import type { CardState, CardValues } from "./launch-state.js";
import { SUGGESTED_MODELS } from "./model-templates.js";
import type { Strings } from "./strings.js";
import type { DraftWhy, EnvReport, GpuInfo, LaunchDraft, Problem } from "./types.js";

const shortGpu = (name: string) => name.replace(/^NVIDIA\s+(GeForce\s+)?/i, "");
const stageOf = (f: FormValues) => (["sft", "dpo", "pt"].includes(f.stage) ? f.stage : "sft") as "sft" | "dpo" | "pt";
const methodOf = (f: FormValues) => (f.method === "full" ? "full" : "lora") as "lora" | "full";

export interface ChecklistCardProps {
  s: Strings;
  mode: CardMode;
  /** What a read-only card shows: the draft, or what started. */
  draft: LaunchDraft;
  /** A live card's values as the user edits them, and the way to change them. */
  state?: CardState;
  onEdit?: (next: CardState) => void;
  why: DraftWhy;
  /** The checklist as the Agent wrote it, to note the rows the user changed; none for a Retrain. */
  suggested?: LaunchDraft | null;
  estimate: string | null;
  /** Whether the model is already downloaded: false adds the first download to the estimate's note. */
  modelCached?: boolean | null;
  /** What the handler found wrong with the draft when it was read. */
  problems: Problem[];
  catalog: DatasetCatalog | null;
  onCatalogChanged: () => void;
  gpus: GpuInfo[];
  env: EnvReport | null;
  /** The run names taken, for a name that follows the model. */
  taken: ReadonlySet<string>;
  /** The home folder, to write folders as ~/…. */
  home: string | null;
  /** Starts the run; a refusal throws (ApiFailure, with the problems). */
  onConfirm?: (values: CardValues) => Promise<void>;
  /** 「继续修改」: back to the composer; no button without it. */
  onKeepChanging?: () => void;
}

export function ChecklistCard(p: ChecklistCardProps) {
  const { s, mode } = p;
  const uid = useId();
  const [open, setOpen] = useState(mode !== "older");
  const [yamlOpen, setYamlOpen] = useState(false);
  const [datasetOpen, setDatasetOpen] = useState(false);
  const [checked, setChecked] = useState<Problem[]>(p.problems);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // A card the conversation has moved past folds away.
  useEffect(() => {
    if (mode === "older") setOpen(false);
  }, [mode]);
  const state = mode === "live" ? p.state : undefined;
  const live = state !== undefined && p.onEdit !== undefined;
  const values: CardValues = state !== undefined ? cardValues(state, p.taken) : p.draft;
  const edit = (next: CardState) => p.onEdit?.(next);
  const set = <K extends Field>(field: K, value: FormValues[K]) => {
    if (state !== undefined) edit(editField(state, field, value));
  };

  // The handler's check of what would start, a moment after each change — of the card, or of the
  // machine (an image check that finishes changes what the demo data may do).
  useEffect(() => {
    if (!live) return;
    const t = setTimeout(() => {
      post<{ problems: Problem[] }>("/config/check", values).then(
        (r) => setChecked(r.problems.filter((x) => x.code !== "not_ready")),
        () => undefined,
      );
    }, 400);
    return () => clearTimeout(t);
  }, [live, values.yaml, values.name, values.gpus.join(","), p.env?.ready ?? null, p.env?.builtinDatasets ?? null]);

  const f = readForm(values.yaml);
  // The estimate is the Agent's: a Retrain has none, and no row for it.
  const rows = rowsFor(values.yaml).filter((row) => row !== "estimate" || (p.estimate ?? "") !== "");
  const numbers = live ? numberIssues(values.yaml) : [];
  const onRow = new Map<RowKey, string[]>();
  const loose: string[] = [];
  for (const problem of live ? checked : []) {
    const row = rowOf(problem);
    if (row === null) loose.push(s.problem(problem));
    else onRow.set(row, [...(onRow.get(row) ?? []), s.problem(problem)]);
  }
  if (live && p.env !== null && !p.env.ready) loose.push(s.problem({ code: "not_ready" }));
  const numberError = (field: Field): string | undefined => {
    const issue = numbers.find((n) => n.field === field);
    return issue === undefined ? undefined : issue.whole ? s.card.badWhole : s.card.badNumber;
  };
  const rowError = (row: RowKey): string | undefined => onRow.get(row)?.join(" ");
  const canConfirm = live && !busy && checked.length === 0 && numbers.length === 0 && p.env?.ready === true;

  const confirm = async () => {
    if (!canConfirm || p.onConfirm === undefined) return;
    setBusy(true);
    setError(null);
    try {
      await p.onConfirm(values);
    } catch (e) {
      if (e instanceof ApiFailure && e.problems.length > 0) setChecked(e.problems);
      else setError(s.actions.failed(e instanceof Error ? e.message : String(e)));
    } finally {
      setBusy(false);
    }
  };

  const stage = stageOf(f);
  const method = methodOf(f);
  // What each row says, read-only (and on the dataset row's disclosure, and in a change note).
  const describe =
    (form: FormValues, v: CardValues) =>
    (row: RowKey): string => {
      const at = form.dataset.indexOf(":");
      const dir = at > 0 ? form.dataset.slice(0, at) : "";
      const datasetName = at > 0 ? form.dataset.slice(at + 1) : form.dataset;
      const list = dir === BUILTIN_TOKEN ? p.catalog?.builtin : dir === DATASETS_TOKEN ? p.catalog?.user : undefined;
      const datasetRows = list?.find((d) => d.name === datasetName)?.rows ?? null;
      const gpuNames = [...new Set(v.gpus.map((g) => p.gpus.find((x) => x.index === g)).filter((g): g is GpuInfo => g !== undefined).map((g) => shortGpu(g.name)))];
      switch (row) {
        case "model":
          return form.model || DASH;
        case "dataset":
          return datasetName === "" ? s.card.pickDataset : datasetRows !== null ? `${datasetName} · ${s.card.rowCount(datasetRows)}` : datasetName;
        case "method":
          return `${s.field.methods[methodOf(form)]} · ${s.field.stages[stageOf(form)]}`;
        case "learningRate":
          return form.learningRate || DASH;
        case "length":
          return form.budget === "epochs" ? s.card.epochs(form.epochs) : s.card.steps(form.maxSteps);
        case "loraRank":
          return s.card.rankAlpha(form.loraRank || DASH, form.loraAlpha);
        case "batch":
          return `${form.batch || DASH} × ${form.accumulation || DASH}`;
        case "gpu":
          return v.gpus.length === 0 ? s.card.pickGpu : `GPU ${v.gpus.join(", ")}${gpuNames.length === 1 ? ` · ${gpuNames[0]}` : ""}`;
        case "name":
          return v.name || DASH;
        case "estimate":
          return p.estimate ?? DASH;
      }
    };
  const text = describe(f, values);
  // A row the user changed from the Agent's checklist no longer carries the Agent's reason, given
  // for another value: it says what changed (「你改为 12 步（AI 原建议 10 步）」). A Retrain's card
  // has no Agent checklist behind it, and no notes.
  const suggested = p.suggested ?? null;
  const changed = suggested !== null ? changedRows(suggested, values) : new Set<RowKey>();
  const stale = suggested !== null ? staleReasons(suggested, values) : new Set<RowKey>();
  const was = suggested !== null ? describe(readForm(suggested.yaml), suggested) : null;

  const steps = { up: s.field.stepUp, down: s.field.stepDown };
  const idOf = (row: RowKey) => `${uid}-${row}`;
  const errorLine = (message: string | undefined) => (message !== undefined ? <p className="lf-card-error">{message}</p> : null);

  /** The control of a row on a live card. */
  const control = (row: RowKey, cs: CardState): ReactNode => {
    switch (row) {
      case "model":
        return (
          <>
            <Input id={idOf(row)} value={f.model} list={`${uid}-models`} spellCheck={false} error={rowError(row)} onChange={(e) => set("model", e.target.value.trim())} />
            <datalist id={`${uid}-models`}>
              {SUGGESTED_MODELS.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
          </>
        );
      case "dataset":
        return (
          <>
            <button type="button" className="lf-card-pick" aria-expanded={datasetOpen} aria-label={s.card.changeDataset} onClick={() => setDatasetOpen(!datasetOpen)}>
              <GlyphIcon d={ICONS.file} />
              <span className="lf-tree-name">{text(row)}</span>
              <span className="lf-grow" />
              <GlyphIcon d={datasetOpen ? ICONS.chevronDown : ICONS.chevronRight} />
            </button>
            {datasetOpen ? (
              <DatasetField s={s} value={f.dataset} stage={f.stage} catalog={p.catalog} home={p.home} onChange={(v) => set("dataset", v)} onUploaded={p.onCatalogChanged} legend={false} />
            ) : null}
            {errorLine(rowError(row))}
          </>
        );
      case "method":
        return (
          <>
            <div className="lf-editor-pair">
              <Segmented
                cols={2}
                value={method}
                onChange={(v) => set("method", v)}
                options={[
                  { value: "lora", label: s.field.methods.lora },
                  { value: "full", label: s.field.methods.full },
                ]}
              />
              <Segmented
                cols={3}
                value={stage}
                onChange={(v) => set("stage", v)}
                options={[
                  { value: "sft", label: s.field.stages.sft },
                  { value: "dpo", label: s.field.stages.dpo },
                  { value: "pt", label: s.field.stages.pt },
                ]}
              />
            </div>
            {errorLine(rowError(row))}
          </>
        );
      case "learningRate": {
        const hint = rateHint(values.yaml);
        return (
          <>
            <Input
              id={idOf(row)}
              value={f.learningRate}
              inputMode="decimal"
              spellCheck={false}
              error={rowError(row) ?? numberError("learningRate")}
              onChange={(e) => set("learningRate", e.target.value.trim())}
            />
            {hint !== null ? <p className="lf-card-hint">{s.card.rateHint[hint]}</p> : null}
          </>
        );
      }
      case "length":
        return (
          <>
            <div className="lf-editor-pair">
              <Segmented
                cols={2}
                value={f.budget}
                onChange={(v) => set("budget", v)}
                options={[
                  { value: "epochs", label: s.field.epochs },
                  { value: "steps", label: s.field.steps },
                ]}
              />
              {f.budget === "epochs" ? (
                <NumberInput id={idOf(row)} value={f.epochs} onChange={(v) => set("epochs", v)} min={0.1} max={1000} step={1} stepLabels={steps} hint={false} error={numberError("epochs")} />
              ) : (
                <NumberInput id={idOf(row)} value={f.maxSteps} onChange={(v) => set("maxSteps", v)} min={1} max={10_000_000} step={10} stepLabels={steps} hint={false} error={numberError("maxSteps")} />
              )}
            </div>
            {errorLine(rowError(row))}
          </>
        );
      case "loraRank":
        return (
          <>
            <div className="lf-editor-pair">
              <NumberInput label={s.field.loraRank} value={f.loraRank} onChange={(v) => set("loraRank", v)} min={1} max={512} step={8} stepLabels={steps} hint={false} error={numberError("loraRank")} />
              <NumberInput label={s.field.loraAlpha} value={f.loraAlpha} onChange={(v) => set("loraAlpha", v)} min={1} max={1024} step={8} stepLabels={steps} hint={false} error={numberError("loraAlpha")} />
            </div>
            {errorLine(rowError(row))}
          </>
        );
      case "batch":
        return (
          <>
            <div className="lf-editor-pair">
              <NumberInput label={s.field.batch} value={f.batch} onChange={(v) => set("batch", v)} min={1} max={4096} step={1} stepLabels={steps} hint={false} error={numberError("batch")} />
              <NumberInput label={s.field.accumulation} value={f.accumulation} onChange={(v) => set("accumulation", v)} min={1} max={4096} step={1} stepLabels={steps} hint={false} error={numberError("accumulation")} />
            </div>
            {errorLine(rowError(row))}
          </>
        );
      case "gpu":
        return (
          <>
            {p.gpus.length > 0 ? <GpuField s={s} gpus={p.gpus} value={cs.gpus} onChange={(next) => edit(editGpus(cs, next))} legend={false} /> : <span className="lf-card-value">{s.card.noGpus}</span>}
            {errorLine(rowError(row))}
          </>
        );
      case "name":
        return <Input id={idOf(row)} value={values.name} spellCheck={false} error={rowError(row)} onChange={(e) => edit(editName(cs, e.target.value))} />;
      case "estimate":
        return <span className="lf-card-value">{text(row)}</span>;
    }
  };

  /** Rows whose control is one input, named by the row's label. */
  const labelled = (row: RowKey) => row === "model" || row === "learningRate" || row === "length" || row === "name";

  if (mode === "older" && !open) {
    return (
      <button type="button" className="lf-card-folded" aria-expanded={false} onClick={() => setOpen(true)}>
        <GlyphIcon d={ICONS.chevronRight} />
        <span>{s.card.older}</span>
        <span className="lf-muted lf-clip">{[f.model.split("/").pop() || DASH, text("length"), values.name].filter((x) => x !== "").join(" · ")}</span>
      </button>
    );
  }

  return (
    <Card as="section" padding="sm" className="lf-card" aria-label={s.card.title}>
      {mode === "older" ? (
        <button type="button" className="lf-card-title lf-card-fold" aria-expanded={true} onClick={() => setOpen(false)}>
          <GlyphIcon d={ICONS.chevronDown} />
          <span>{s.card.older}</span>
        </button>
      ) : (
        <div className="lf-card-title">{s.card.title}</div>
      )}
      <ul className="lf-card-rows">
        {rows.map((row) => {
          const whyKey = WHY_OF[row];
          const why =
            was !== null && changed.has(row)
              ? s.card.changed(text(row), was(row))
              : stale.has(row)
                ? undefined
                : whyKey !== null
                  ? p.why[whyKey]
                  : row === "estimate"
                    ? p.modelCached === false
                      ? s.card.estimateNoteDownload
                      : s.card.estimateNote
                    : undefined;
          return (
            <li key={row} className="lf-card-row">
              {live && labelled(row) ? (
                <label className="lf-card-label" htmlFor={idOf(row)}>
                  {s.card.rows[row]}
                </label>
              ) : (
                <span className="lf-card-label">{s.card.rows[row]}</span>
              )}
              <div className="lf-card-control">
                {live && state !== undefined ? control(row, state) : <span className="lf-card-value">{text(row)}</span>}
                {why !== undefined ? <p className="lf-card-why">{why}</p> : null}
              </div>
            </li>
          );
        })}
      </ul>
      <div className="lf-card-advanced">
        <button type="button" className="lf-card-fold" aria-expanded={yamlOpen} onClick={() => setYamlOpen(!yamlOpen)}>
          <GlyphIcon d={yamlOpen ? ICONS.chevronDown : ICONS.chevronRight} />
          <span>{s.card.advanced}</span>
        </button>
        <Fold open={yamlOpen}>
          <div className="lf-stack-tight lf-card-yaml">
            <p className="lf-muted lf-note">{s.card.advancedHint}</p>
            {live && state !== undefined ? (
              <Textarea aria-label={s.card.advanced} mono rows={16} spellCheck={false} value={values.yaml} onChange={(e) => edit(editYaml(state, e.target.value))} />
            ) : (
              <pre className="lf-log lf-card-pre">{values.yaml}</pre>
            )}
          </div>
        </Fold>
      </div>
      {live ? (
        <>
          {loose.length > 0 ? (
            <div className="lf-card-problems">
              <span>{s.card.problems}</span>
              <ul>
                {loose.map((t, i) => (
                  <li key={i}>{t}</li>
                ))}
              </ul>
            </div>
          ) : null}
          {error !== null ? (
            <Notice tone="danger" variant="inline">
              {error}
            </Notice>
          ) : null}
          <div className="lf-card-foot">
            <Button variant="primary" size="sm" disabled={!canConfirm} loading={busy} loadingLabel={s.card.confirming} onClick={() => void confirm()} leading={<GlyphIcon d={ICONS.play} />}>
              {s.card.confirm}
            </Button>
            {p.onKeepChanging !== undefined ? (
              <Button variant="ghost" size="sm" onClick={p.onKeepChanging}>
                {s.card.keepChanging}
              </Button>
            ) : null}
            <span className="lf-muted lf-card-note">{s.card.confirmHint}</span>
          </div>
        </>
      ) : null}
    </Card>
  );
}
