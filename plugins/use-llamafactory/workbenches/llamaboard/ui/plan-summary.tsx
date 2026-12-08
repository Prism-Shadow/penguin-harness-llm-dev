/**
 * The plan: the decisions that matter, one card each — model, dataset (with its rows), method,
 * length, GPU, run name. A card opens its own small editor in place, under its row, one at a
 * time; Escape or Done closes it. A field the last AI draft changed carries a quiet mark until
 * the user edits it. Everything else is under 「更多参数」 (./more-settings.tsx).
 */
import { Fragment, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Button, GlyphIcon, ICONS, Input, NumberInput, Segmented } from "@prismshadow/penguin-ui";
import { applyField, BUILTIN_TOKEN, DATASETS_TOKEN, readForm } from "./config-form.js";
import type { Field, FormValues } from "./config-form.js";
import { DatasetField } from "./dataset-field.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { GpuField } from "./gpu-field.js";
import type { LaunchState, PlanKey } from "./launch-state.js";
import { PLAN_KEYS } from "./launch-state.js";
import { SUGGESTED_MODELS } from "./model-templates.js";
import type { Strings } from "./strings.js";
import type { GpuInfo } from "./types.js";

export type Edit = (patch: Partial<Pick<LaunchState, "yaml" | "name" | "nameAuto" | "gpus" | "templateManual">>) => void;

/** Writes one form field into the YAML, the way every editor of the page does. */
export function fieldWriter(state: LaunchState, edit: Edit) {
  return <K extends Field>(field: K, value: FormValues[K]) =>
    edit({
      yaml: applyField(state.yaml, field, value, { keepTemplate: state.templateManual }),
      ...(field === "template" ? { templateManual: true } : {}),
    });
}

const shortGpu = (name: string) => name.replace(/^NVIDIA\s+(GeForce\s+)?/i, "");

export function PlanSummary({
  s,
  state,
  edit,
  catalog,
  gpus,
  name,
  home = null,
  onUploaded,
}: {
  s: Strings;
  state: LaunchState;
  edit: Edit;
  catalog: DatasetCatalog | null;
  /** The home folder, to write folders as ~/…. */
  home?: string | null;
  gpus: GpuInfo[];
  /** The run name as it will start: the user's, or the one that follows the model. */
  name: string;
  onUploaded: () => void;
}) {
  const [open, setOpen] = useState<PlanKey | null>(null);
  const f = readForm(state.yaml);
  const set = fieldWriter(state, edit);

  useEffect(() => {
    if (open === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(null);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);

  const at = f.dataset.indexOf(":");
  const dir = at > 0 ? f.dataset.slice(0, at) : "";
  const datasetName = at > 0 ? f.dataset.slice(at + 1) : "";
  const list = dir === BUILTIN_TOKEN ? catalog?.builtin : dir === DATASETS_TOKEN ? catalog?.user : undefined;
  const dataset = list?.find((d) => d.name === datasetName) ?? null;
  const picked = state.gpus.map((g) => gpus.find((x) => x.index === g)).filter((g): g is GpuInfo => g !== undefined);
  const gpuNames = [...new Set(picked.map((g) => shortGpu(g.name)))];

  const values: Record<PlanKey, { text: string; full?: string; missing?: boolean }> = {
    model: { text: f.model.split("/").pop() || "—", full: f.model },
    dataset:
      datasetName === ""
        ? { text: s.plan.pickDataset, missing: true }
        : { text: dataset?.rows != null ? `${datasetName} · ${s.plan.rows(dataset.rows)}` : datasetName },
    method: {
      text: `${s.field.methods[f.method === "full" ? "full" : "lora"]} · ${(s.field.stages as Record<string, string>)[f.stage] ?? f.stage}`,
    },
    length: { text: f.budget === "epochs" ? s.plan.epochs(f.epochs) : s.plan.steps(f.maxSteps) },
    gpu:
      state.gpus.length === 0
        ? { text: s.plan.pickGpu, missing: true }
        : { text: `GPU ${state.gpus.join(", ")}${gpuNames.length === 1 ? ` · ${gpuNames[0]}` : ""}` },
    name: { text: name },
  };
  const steps = { up: s.field.stepUp, down: s.field.stepDown };

  const editor = (key: PlanKey): ReactNode => {
    switch (key) {
      case "model":
        return (
          <>
            <Input aria-label={s.plan.model} hint={s.field.modelHint} value={f.model} list="lf-models" spellCheck={false} onChange={(e) => set("model", e.target.value.trim())} />
            <datalist id="lf-models">
              {SUGGESTED_MODELS.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
          </>
        );
      case "dataset":
        return <DatasetField s={s} value={f.dataset} stage={f.stage} catalog={catalog} home={home} onChange={(v) => set("dataset", v)} onUploaded={onUploaded} legend={false} />;
      case "method":
        return (
          <div className="lf-editor-pair">
            <Segmented
              cols={2}
              value={(f.method === "full" ? "full" : "lora") as "lora" | "full"}
              onChange={(v) => set("method", v)}
              options={[
                { value: "lora", label: s.field.methods.lora },
                { value: "full", label: s.field.methods.full },
              ]}
            />
            <Segmented
              cols={3}
              value={(["sft", "dpo", "pt"].includes(f.stage) ? f.stage : "sft") as "sft" | "dpo" | "pt"}
              onChange={(v) => set("stage", v)}
              options={[
                { value: "sft", label: s.field.stages.sft },
                { value: "dpo", label: s.field.stages.dpo },
                { value: "pt", label: s.field.stages.pt },
              ]}
            />
          </div>
        );
      case "length":
        return (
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
              <NumberInput label={s.field.epochs} value={f.epochs} onChange={(v) => set("epochs", v)} min={0.1} max={1000} step={1} stepLabels={steps} />
            ) : (
              <NumberInput label={s.field.steps} value={f.maxSteps} onChange={(v) => set("maxSteps", v)} min={1} max={10_000_000} step={10} stepLabels={steps} />
            )}
          </div>
        );
      case "gpu":
        return <GpuField s={s} gpus={gpus} value={state.gpus} onChange={(next) => edit({ gpus: next })} legend={false} />;
      case "name":
        return (
          <Input
            aria-label={s.plan.name}
            hint={s.field.nameHint}
            value={name}
            spellCheck={false}
            onChange={(e) => {
              const typed = e.target.value.trim();
              edit({ name: typed, nameAuto: typed === "" });
            }}
          />
        );
    }
  };

  return (
    <div className="lf-plan">
      {PLAN_KEYS.map((key) => {
        const v = values[key];
        const marked = state.marks.includes(key);
        const isOpen = open === key;
        return (
          <Fragment key={key}>
            <button
              type="button"
              className="lf-plan-card"
              aria-expanded={isOpen}
              aria-label={s.plan.edit(s.plan[key])}
              onClick={() => setOpen(isOpen ? null : key)}
            >
              <span className="lf-plan-label">
                {s.plan[key]}
                {marked ? (
                  <span className="lf-plan-mark" data-tooltip={s.plan.aiChanged}>
                    <GlyphIcon d={ICONS.sparkle} />
                  </span>
                ) : null}
              </span>
              <span className={v.missing ? "lf-plan-value lf-plan-missing" : "lf-plan-value"} data-tooltip={v.full}>
                {v.text}
              </span>
            </button>
            {isOpen ? (
              <div className="lf-plan-editor" role="group" aria-label={s.plan[key]}>
                <div className="lf-plan-editor-body">{editor(key)}</div>
                <div className="lf-plan-editor-foot">
                  <Button size="sm" variant="ghost" onClick={() => setOpen(null)}>
                    {s.plan.done}
                  </Button>
                </div>
              </div>
            ) : null}
          </Fragment>
        );
      })}
    </div>
  );
}
