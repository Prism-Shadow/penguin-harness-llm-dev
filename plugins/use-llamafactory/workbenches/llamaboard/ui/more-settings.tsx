/**
 * 「更多参数」: what the plan summary leaves out — the template, LoRA rank, learning rate, cutoff,
 * batch and accumulation, the eval split — and under them the YAML itself, which the form and
 * these fields are views of and which is what is saved. Folded until asked for; its title says
 * how many of these the last AI draft changed.
 */
import { useState } from "react";
import { Checkbox, Fold, GlyphIcon, ICONS, Input, NumberInput, Textarea } from "@prismshadow/penguin-ui";
import { readForm } from "./config-form.js";
import type { LaunchState } from "./launch-state.js";
import { MORE_KEYS } from "./launch-state.js";
import { guessTemplate, KNOWN_TEMPLATES } from "./model-templates.js";
import { fieldWriter } from "./plan-summary.js";
import type { Edit } from "./plan-summary.js";
import type { Strings } from "./strings.js";

export function MoreSettings({ s, state, edit }: { s: Strings; state: LaunchState; edit: Edit }) {
  const [open, setOpen] = useState(false);
  const f = readForm(state.yaml);
  const set = fieldWriter(state, edit);
  const steps = { up: s.field.stepUp, down: s.field.stepDown };
  const guessed = guessTemplate(f.model);
  const thinkingTemplate = /^(?:qwen3|qwen3_5|qwen3_vl|qwen3_omni)$/.test(f.template);
  const changed = state.marks.filter((m) => (MORE_KEYS as readonly string[]).includes(m)).length;

  return (
    <section className="lf-more">
      <button type="button" className="lf-more-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <GlyphIcon d={open ? ICONS.chevronDown : ICONS.chevronRight} />
        <span>{s.more.title}</span>
        {changed > 0 ? (
          <span className="lf-muted lf-more-meta">
            <GlyphIcon d={ICONS.sparkle} />
            {s.more.aiChanged(changed)}
          </span>
        ) : null}
      </button>
      <Fold open={open}>
        <div className="lf-more-body">
          <div className="lf-form">
            <div className="lf-field">
              <Input
                label={s.field.template}
                hint={!state.templateManual && guessed !== null && guessed.template === f.template ? s.field.templateAuto : undefined}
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
            <div className="lf-field">
              <Input label={s.field.learningRate} value={f.learningRate} spellCheck={false} inputMode="decimal" onChange={(e) => set("learningRate", e.target.value.trim())} />
            </div>
            {f.method !== "full" ? (
              <div className="lf-field">
                <NumberInput label={s.field.loraRank} value={f.loraRank} onChange={(v) => set("loraRank", v)} min={1} max={512} step={8} stepLabels={steps} />
              </div>
            ) : null}
            <div className="lf-field">
              <NumberInput label={s.field.cutoff} value={f.cutoff} onChange={(v) => set("cutoff", v)} min={16} max={131072} step={256} stepLabels={steps} />
            </div>
            <div className="lf-field">
              <NumberInput label={s.field.batch} value={f.batch} onChange={(v) => set("batch", v)} min={1} max={4096} step={1} stepLabels={steps} />
            </div>
            <div className="lf-field">
              <NumberInput label={s.field.accumulation} value={f.accumulation} onChange={(v) => set("accumulation", v)} min={1} max={4096} step={1} stepLabels={steps} />
            </div>
            <div className="lf-field">
              <NumberInput label={s.field.valSize} hint={s.field.valHint} value={f.valSize} onChange={(v) => set("valSize", v)} min={0} max={0.5} step={0.05} stepLabels={steps} />
            </div>
          </div>
          <div className="lf-stack-tight">
            <span className="lf-yaml-title">{s.launch.advanced}</span>
            <p className="lf-muted lf-note">{s.launch.advancedHint}</p>
            <Textarea aria-label={s.launch.advanced} mono rows={20} spellCheck={false} value={state.yaml} onChange={(e) => edit({ yaml: e.target.value })} />
          </div>
        </div>
      </Fold>
    </section>
  );
}
