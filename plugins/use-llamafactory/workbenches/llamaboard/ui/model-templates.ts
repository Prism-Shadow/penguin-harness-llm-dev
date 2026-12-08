/**
 * The LlamaFactory chat template of a Hugging Face model id, for the families LlamaFactory maps
 * (its `register_model_group(..., template=...)` table), so the launch form fills the template
 * when the model changes. `thinking: false` marks LlamaFactory's reasoning templates, trained on
 * answers without a thinking part with `enable_thinking: false`.
 *
 * The first rule that matches wins, so narrower rules come before the family's general one. An id
 * no rule knows leaves the template to the user.
 */

export interface TemplateGuess {
  template: string;
  /** Write `enable_thinking: false` with it. */
  noThinking: boolean;
}

const RULES: readonly [RegExp, string, boolean][] = [
  [/^Qwen\/Qwen3\.5-/i, "qwen3_5", true],
  [/^Qwen\/Qwen3-VL-.*-Instruct/i, "qwen3_vl_nothink", false],
  [/^Qwen\/Qwen3-VL-/i, "qwen3_vl", true],
  [/^Qwen\/Qwen3-Omni-.*-Thinking/i, "qwen3_omni", true],
  [/^Qwen\/Qwen3-Omni-/i, "qwen3_omni_nothink", false],
  [/^Qwen\/Qwen3-(?:Next-)?[\w.]*-Instruct-2507|^Qwen\/Qwen3-Next-[\w.]*-Instruct$/i, "qwen3_nothink", false],
  [/^Qwen\/Qwen3-/i, "qwen3", true],
  [/^Qwen\/Qwen2(?:\.5)?-VL-/i, "qwen2_vl", false],
  [/^Qwen\/Qwen2(?:\.5)?-Omni-/i, "qwen2_omni", false],
  [/^Qwen\/Qwen2(?:\.5)?-Audio-/i, "qwen2_audio", false],
  [/^Qwen\/(?:Qwen2(?:\.5)?(?:-Math|-Coder)?-|QwQ-)/i, "qwen", false],
  [/^deepseek-ai\/DeepSeek-R1/i, "deepseekr1", false],
  [/^deepseek-ai\/DeepSeek-V3|^deepseek-ai\/DeepSeek-V2\.5/i, "deepseek3", false],
  [/^meta-llama\/Llama-4-/i, "llama4", false],
  [/^meta-llama\/Llama-3\.2-\d+B-Vision/i, "mllama", false],
  [/^meta-llama\/(?:Meta-)?Llama-3/i, "llama3", false],
  [/^meta-llama\/Llama-2-/i, "llama2", false],
  [/^google\/gemma-3n-/i, "gemma3n", false],
  [/^google\/gemma-3-1b/i, "gemma2", false],
  [/^google\/gemma-3-/i, "gemma3", false],
  [/^google\/gemma-2-/i, "gemma2", false],
  [/^zai-org\/GLM-4\.5V|^zai-org\/GLM-4\.6V/i, "glm4_5v", false],
  [/^zai-org\/GLM-4\.5/i, "glm4_moe", false],
  [/^zai-org\/GLM-Z1-/i, "glmz1", false],
  [/^zai-org\/glm-4-9b|^zai-org\/GLM-4-\d+B-/i, "glm4", false],
  [/^mistralai\/Ministral-3-/i, "ministral3", false],
  [/^mistralai\/(?:Ministral-8B|Mistral-Nemo)/i, "ministral", false],
  [/^mistralai\/(?:Mistral-Small|Devstral-Small)/i, "mistral_small", false],
  [/^mistralai\/(?:Mistral-7B|Mixtral-|Codestral-)/i, "mistral", false],
  [/^microsoft\/phi-4$/i, "phi4", false],
  [/^microsoft\/Phi-4-mini/i, "phi4_mini", false],
  [/^microsoft\/Phi-3-small/i, "phi_small", false],
  [/^microsoft\/Phi-3(?:\.5)?-/i, "phi", false],
  [/^HuggingFaceTB\/SmolLM2-/i, "smollm2", false],
  [/^HuggingFaceTB\/SmolLM-/i, "smollm", false],
  [/^01-ai\/Yi-/i, "yi", false],
  [/^internlm\/internlm(?:2|2_5|3)-/i, "intern2", false],
  [/^ibm-granite\/granite-3\./i, "granite3", false],
  [/^tencent\/Hunyuan-/i, "hunyuan", false],
];

export function guessTemplate(model: string): TemplateGuess | null {
  const id = model.trim();
  for (const [pattern, template, noThinking] of RULES) if (pattern.test(id)) return { template, noThinking };
  return null;
}

/** Templates the form offers to pick from. */
export const KNOWN_TEMPLATES: readonly string[] = [...new Set(RULES.map(([, t]) => t))].sort();

/** Models the form suggests. */
export const SUGGESTED_MODELS: readonly string[] = [
  "Qwen/Qwen3.5-0.8B",
  "Qwen/Qwen3.5-2B",
  "Qwen/Qwen3.5-4B",
  "Qwen/Qwen3.5-9B",
  "Qwen/Qwen3-1.7B",
  "Qwen/Qwen2.5-1.5B-Instruct",
  "meta-llama/Llama-3.2-1B-Instruct",
  "google/gemma-3-1b-it",
  "HuggingFaceTB/SmolLM2-360M-Instruct",
];
