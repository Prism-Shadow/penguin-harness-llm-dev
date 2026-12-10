/**
 * What a failed run's page says went wrong, in a sentence. Out of memory reads differently on a
 * LoRA run — LoRA is already the way to save memory, so the advice is a lower rank, batch 1 or a
 * shorter cutoff — and LlamaFactory trains LoRA when the config names no method.
 */
import type { Strings } from "./strings.js";
import type { FailureKind } from "./types.js";

export function failureText(s: Strings, kind: FailureKind, finetuningType: string | null): string {
  const lora = finetuningType === null || finetuningType === "lora";
  return kind === "oom" && lora ? s.failure.oomLora : s.failure.kinds[kind];
}
