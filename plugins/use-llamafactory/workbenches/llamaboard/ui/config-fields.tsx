/**
 * The launch form's fields — model, template, dataset, stage, method, the training numbers, the
 * eval split, the GPUs and the run name — each read from the YAML and written back into it
 * through ./config-form.ts, so the form always shows what will run.
 */
import { Checkbox, FieldLegend, Input, NumberInput, Segmented } from "@prismshadow/penguin-ui";
import { applyField, readForm } from "./config-form.js";
import type { Field, FormValues } from "./config-form.js";
import { DatasetField } from "./dataset-field.js";
import type { DatasetCatalog } from "./dataset-field.js";
import { GpuField } from "./gpu-field.js";
import { guessTemplate, KNOWN_TEMPLATES, SUGGESTED_MODELS } from "./model-templates.js";
import type { Strings } from "./strings.js";
import type { GpuInfo } from "./types.js";

export interface Draft {
  yaml: string;
  name: string;
  /** The name follows the model and method until the user types one. */
  nameAuto: boolean;
  gpus: number[];
  /** The user chose the template; a new model then leaves it alone. */
  templateManual: boolean;
}

export function ConfigFields({
  s,
  draft,
  setDraft,
  catalog,
  gpus,
  suggestedName,
  onUploaded,
}: {
  s: Strings;
  draft: Draft;
  setDraft: (next: (prev: Draft) => Draft) => void;
  catalog: DatasetCatalog | null;
  gpus: GpuInfo[];
  suggestedName: string;
  onUploaded: () => void;
}) {
  const f = readForm(draft.yaml);
  const set = <K extends Field>(field: K, value: FormValues[K]) =>
    setDraft((d) => ({
      ...d,
      yaml: applyField(d.yaml, field, value, { keepTemplate: d.templateManual }),
      templateManual: field === "template" ? true : d.templateManual,
    }));
  const steps = { up: s.field.stepUp, down: s.field.stepDown };
  const guessed = guessTemplate(f.model);
  const thinkingTemplate = /^(?:qwen3|qwen3_5|qwen3_vl|qwen3_omni)$/.test(f.template);

  return (
    <div className="lf-form">
      <div className="lf-field">
        <Input label={s.field.model} hint={s.field.modelHint} value={f.model} list="lf-models" spellCheck={false} onChange={(e) => set("model", e.target.value.trim())} />
        <datalist id="lf-models">
          {SUGGESTED_MODELS.map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
      </div>
      <div className="lf-field">
        <Input
          label={s.field.template}
          hint={!draft.templateManual && guessed !== null && guessed.template === f.template ? s.field.templateAuto : undefined}
          value={f.template}
          list="lf-templates"
          spellCheck={false}
          onChange={(e) => set("template", e.target.value.trim())}
        />
        <datalist id="lf-templates">
          {KNOWN_TEMPLATES.map((t) => (
            <option key={t} value={t} />
          ))}
        </datalist>
        {thinkingTemplate ? <Checkbox size="sm" checked={f.noThinking} onChange={(on) => set("noThinking", on)} label={s.field.noThinking} /> : null}
      </div>

      <DatasetField s={s} value={f.dataset} stage={f.stage} catalog={catalog} onChange={(v) => set("dataset", v)} onUploaded={onUploaded} />

      <fieldset className="lf-field lf-fieldset">
        <FieldLegend>{s.field.stage}</FieldLegend>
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
      </fieldset>
      <fieldset className="lf-field lf-fieldset">
        <FieldLegend>{s.field.method}</FieldLegend>
        <Segmented
          cols={2}
          value={(f.method === "full" ? "full" : "lora") as "lora" | "full"}
          onChange={(v) => set("method", v)}
          options={[
            { value: "lora", label: s.field.methods.lora },
            { value: "full", label: s.field.methods.full },
          ]}
        />
        {f.method !== "full" ? <NumberInput label={s.field.loraRank} value={f.loraRank} onChange={(v) => set("loraRank", v)} min={1} max={512} step={8} stepLabels={steps} /> : null}
      </fieldset>

      <div className="lf-field">
        <Input label={s.field.learningRate} value={f.learningRate} spellCheck={false} inputMode="decimal" onChange={(e) => set("learningRate", e.target.value.trim())} />
      </div>
      <fieldset className="lf-field lf-fieldset">
        <FieldLegend>{s.field.budget}</FieldLegend>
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
      </fieldset>

      <div className="lf-field">
        <NumberInput label={s.field.cutoff} value={f.cutoff} onChange={(v) => set("cutoff", v)} min={16} max={131072} step={256} stepLabels={steps} />
      </div>
      <div className="lf-field lf-pair">
        <NumberInput label={s.field.batch} value={f.batch} onChange={(v) => set("batch", v)} min={1} max={4096} step={1} stepLabels={steps} />
        <NumberInput label={s.field.accumulation} value={f.accumulation} onChange={(v) => set("accumulation", v)} min={1} max={4096} step={1} stepLabels={steps} />
      </div>
      <div className="lf-field">
        <NumberInput label={s.field.valSize} hint={s.field.valHint} value={f.valSize} onChange={(v) => set("valSize", v)} min={0} max={0.5} step={0.05} stepLabels={steps} />
      </div>
      <div className="lf-field">
        <Input
          label={s.field.name}
          hint={s.field.nameHint}
          value={draft.nameAuto ? suggestedName : draft.name}
          spellCheck={false}
          onChange={(e) => {
            const name = e.target.value.trim();
            setDraft((d) => ({ ...d, name, nameAuto: name === "" }));
          }}
        />
      </div>

      <GpuField s={s} gpus={gpus} value={draft.gpus} onChange={(next) => setDraft((d) => ({ ...d, gpus: next }))} />
    </div>
  );
}
