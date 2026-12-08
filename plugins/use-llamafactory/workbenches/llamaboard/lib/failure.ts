/**
 * What a failed run's error line means, in one word the page turns into a plain sentence: the
 * failures the Skill's table lists (out of memory, a torch too old for the GPU, a template or a
 * dataset LlamaFactory does not know, the Hub out of reach, …), and `other` for the rest.
 */
import type { FailureKind } from "./types.js";

const KINDS: readonly [FailureKind, RegExp][] = [
  ["oom", /CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED/i],
  ["no_kernel", /no kernel image is available/i],
  ["torch_version", /Unsupported torch version/i],
  ["uid", /getpwuid\(\): uid not found/i],
  ["template", /Template .* does not exist|template .* not (?:found|supported)|Please specify (?:a |the )?template/i],
  ["no_samples", /Cannot find valid samples/i],
  ["dataset", /Undefined dataset|dataset_info\.json|File .* not found|Unknown dataset|Cannot open .*dataset|column.*not.*found/i],
  ["output_exists", /Output directory .* already exists/i],
  ["hub", /huggingface\.co|hf-mirror|modelscope|MaxRetryError|ConnectionError|ConnectTimeout|Read timed out|LocalEntryNotFoundError|couldn't connect|offline mode/i],
  ["docker", /^docker: Error/],
  ["killed", /\bKilled\b|exited with status 13[47]\b/],
];

export function classifyFailure(line: string): FailureKind {
  for (const [kind, pattern] of KINDS) if (pattern.test(line)) return kind;
  return "other";
}
