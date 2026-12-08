/**
 * The launch form's GPUs: one chip per GPU, several may be picked. A chip says how much memory is
 * in use and, when the GPU is busy, which run holds it — a run on a busy GPU waits in the queue.
 */
import { ChoiceGroup, FieldLegend } from "@prismshadow/penguin-ui";
import { gb } from "./strings.js";
import type { Strings } from "./strings.js";
import type { GpuInfo } from "./types.js";

export function GpuField({
  s,
  gpus,
  value,
  onChange,
  legend = true,
}: {
  s: Strings;
  gpus: GpuInfo[];
  value: number[];
  onChange: (gpus: number[]) => void;
  /** Name the field (off inside an editor that already does). */
  legend?: boolean;
}) {
  if (gpus.length === 0) return null;
  return (
    <fieldset className="lf-field-wide lf-fieldset lf-stack-tight">
      {legend ? <FieldLegend>{s.field.gpus}</FieldLegend> : null}
      <ChoiceGroup
        multiple
        shape="chip"
        size="sm"
        aria-label={s.field.gpus}
        value={value.map(String)}
        onChange={(values) => onChange(values.map(Number))}
        options={gpus.map((g) => {
          const busy = g.run !== null ? s.field.gpuHeldBy(g.run) : g.external ? s.field.gpuInUse : null;
          return {
            value: String(g.index),
            label: (
              <span className="lf-gpu-chip" data-tooltip={g.name}>
                <span>GPU {g.index}</span>
                <span className="lf-muted">{s.field.gpuMemory(gb(g.memoryUsedMiB), gb(g.memoryTotalMiB))}</span>
                {busy !== null ? <span className="lf-muted">· {busy}</span> : null}
              </span>
            ),
          };
        })}
      />
    </fieldset>
  );
}
