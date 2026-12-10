/**
 * The launch form and its YAML, two views of one config.
 *
 * Given the YAML the launch form holds,
 * when the user changes a field of the form or edits the YAML by hand,
 * then the form reads what the YAML says, a field writes only the keys it owns — in place, with
 * the line's comment kept, or into its section — a key the user added by hand survives every
 * form edit, the template follows the model until the user picks one, and what the form writes
 * is a config the handler accepts.
 */
import { describe, expect, it } from "vitest";
import { checkConfig } from "../workbenches/llamaboard/lib/config-check.js";
import { applyField, DEFAULT_YAML, readForm } from "../workbenches/llamaboard/ui/config-form.js";
import { guessTemplate } from "../workbenches/llamaboard/ui/model-templates.js";
import { readLines, setKey } from "../workbenches/llamaboard/ui/yaml-lines.js";

const keys = (yaml: string) => Object.fromEntries([...readLines(yaml).values()].map((l) => [l.key, l.value]));
const placement = { runsRoot: "/r", run: "x", datasetsDir: "/d", builtin: true, userDatasets: new Set(["mine"]) };

describe("reading the form from the YAML", () => {
  it("shows the default config as a LoRA SFT of Qwen3.5-0.8B on a demo dataset", () => {
    expect(readForm(DEFAULT_YAML)).toMatchObject({
      model: "Qwen/Qwen3.5-0.8B",
      template: "qwen3_5",
      noThinking: true,
      dataset: "<builtin>:alpaca_en_demo",
      stage: "sft",
      method: "lora",
      loraRank: "16",
      loraAlpha: "32",
      learningRate: "1.0e-4",
      budget: "epochs",
      epochs: "3",
      valSize: "0.1",
    });
  });

  it("is a config the handler accepts as it stands", () => {
    expect(checkConfig(DEFAULT_YAML, placement).problems).toEqual([]);
  });

  it("follows a hand edit of the YAML", () => {
    const edited = DEFAULT_YAML.replace("num_train_epochs: 3", "max_steps: 60").replace("val_size: 0.1", "val_size: 0.2 # more eval");
    expect(readForm(edited)).toMatchObject({ budget: "steps", maxSteps: "60", valSize: "0.2" });
  });
});

describe("a form field written into the YAML", () => {
  it("switches the method: full drops the LoRA keys, LoRA brings them back with alpha at twice the rank and dropout 0.05", () => {
    expect(keys(DEFAULT_YAML)).toMatchObject({ lora_rank: "16", lora_alpha: "32", lora_dropout: "0.05", lora_target: "all" });
    const full = applyField(DEFAULT_YAML, "method", "full");
    expect(keys(full)).toMatchObject({ finetuning_type: "full" });
    for (const key of ["lora_rank", "lora_alpha", "lora_dropout", "lora_target"]) expect(keys(full)).not.toHaveProperty(key);
    const lora = applyField(applyField(full, "method", "lora"), "loraRank", "8");
    expect(keys(lora)).toMatchObject({ finetuning_type: "lora", lora_rank: "8", lora_alpha: "16", lora_dropout: "0.05", lora_target: "all" });
  });

  it("moves the learning rate with the method, LoRA's 1e-4 to a full fine-tune's 1e-5 and back, unless it is pinned", () => {
    const full = applyField(DEFAULT_YAML, "method", "full");
    expect(keys(full).learning_rate).toBe("1.0e-5");
    expect(keys(applyField(full, "method", "lora")).learning_rate).toBe("1.0e-4");
    // Another rate keeps its place relative to the method's usual one.
    expect(keys(applyField(applyField(DEFAULT_YAML, "learningRate", "2.0e-4"), "method", "full")).learning_rate).toBe("2.0e-5");
    // A rate the user or the request set stays as it is.
    const pinned = applyField(applyField(DEFAULT_YAML, "learningRate", "3.0e-5"), "method", "full", { pinned: new Set(["learning_rate"]) });
    expect(keys(pinned)).toMatchObject({ finetuning_type: "full", learning_rate: "3.0e-5" });
    // Its output is a float YAML 1.1 reads, and a config the handler accepts.
    expect(checkConfig(full, placement).problems).toEqual([]);
  });

  it("takes alpha along with a new LoRA rank only while alpha is twice the rank, and never a pinned alpha", () => {
    expect(keys(applyField(DEFAULT_YAML, "loraRank", "8"))).toMatchObject({ lora_rank: "8", lora_alpha: "16" });
    const own = applyField(DEFAULT_YAML, "loraAlpha", "64");
    expect(keys(applyField(own, "loraRank", "8"))).toMatchObject({ lora_rank: "8", lora_alpha: "64" });
    expect(keys(applyField(DEFAULT_YAML, "loraRank", "8", { pinned: new Set(["lora_alpha"]) }))).toMatchObject({ lora_rank: "8", lora_alpha: "32" });
    expect(readForm(own).loraAlpha).toBe("64");
  });

  it("switches the length between epochs and steps, keeping one of them", () => {
    const steps = applyField(applyField(DEFAULT_YAML, "budget", "steps"), "maxSteps", "30");
    expect(keys(steps)).toMatchObject({ max_steps: "30", eval_steps: "5" });
    expect(keys(steps)).not.toHaveProperty("num_train_epochs");
    expect(keys(applyField(steps, "budget", "epochs"))).toMatchObject({ num_train_epochs: "3" });
  });

  it("turns the eval split off and on with the keys it needs", () => {
    const off = applyField(DEFAULT_YAML, "valSize", "0");
    for (const key of ["val_size", "eval_strategy", "eval_steps", "per_device_eval_batch_size"]) expect(keys(off)).not.toHaveProperty(key);
    expect(keys(applyField(off, "valSize", "0.1"))).toMatchObject({ val_size: "0.1", eval_strategy: "steps" });
  });

  it("sets DPO's preference keys for the DPO stage and drops them again", () => {
    const dpo = applyField(DEFAULT_YAML, "stage", "dpo");
    expect(keys(dpo)).toMatchObject({ stage: "dpo", pref_beta: "0.1", pref_loss: "sigmoid" });
    expect(keys(applyField(dpo, "stage", "sft"))).not.toHaveProperty("pref_beta");
  });

  it("picks the dataset and its folder together", () => {
    const mine = applyField(DEFAULT_YAML, "dataset", "<datasets>:mine");
    expect(keys(mine)).toMatchObject({ dataset_dir: "<datasets>", dataset: "mine" });
    expect(checkConfig(mine, placement).problems).toEqual([]);
  });

  it("keeps a key the user added by hand, and a line's comment", () => {
    const hand = setKey(DEFAULT_YAML, "neftune_noise_alpha", "5").replace("learning_rate: 1.0e-4", "learning_rate: 1.0e-4 # tuned");
    const after = applyField(applyField(hand, "learningRate", "5.0e-5"), "method", "full", { pinned: new Set(["learning_rate"]) });
    expect(after).toContain("neftune_noise_alpha: 5");
    expect(after).toContain("learning_rate: 5.0e-5 # tuned");
  });

  it("adds a missing key into its section, not at the end", () => {
    const y = setKey("### model\nmodel_name_or_path: a/b\n\n### train\nbf16: true\n", "template", "llama3");
    expect(y.split("\n").slice(0, 3)).toEqual(["### model", "model_name_or_path: a/b", "template: llama3"]);
  });
});

describe("the template", () => {
  it("follows the model until the user picks one", () => {
    const llama = applyField(DEFAULT_YAML, "model", "meta-llama/Llama-3.2-1B-Instruct");
    expect(keys(llama)).toMatchObject({ template: "llama3" });
    expect(keys(llama)).not.toHaveProperty("enable_thinking");
    const kept = applyField(applyField(llama, "template", "llama3"), "model", "Qwen/Qwen3-1.7B", { keepTemplate: true });
    expect(keys(kept)).toMatchObject({ model_name_or_path: "Qwen/Qwen3-1.7B", template: "llama3" });
  });

  it("knows the families LlamaFactory maps, with the reasoning templates trained without thinking", () => {
    expect(guessTemplate("Qwen/Qwen3.5-0.8B")).toEqual({ template: "qwen3_5", noThinking: true });
    expect(guessTemplate("Qwen/Qwen3-4B-Instruct-2507")).toEqual({ template: "qwen3_nothink", noThinking: false });
    expect(guessTemplate("Qwen/Qwen2.5-1.5B-Instruct")).toEqual({ template: "qwen", noThinking: false });
    expect(guessTemplate("google/gemma-3-1b-it")).toEqual({ template: "gemma2", noThinking: false });
    expect(guessTemplate("someone/unknown-model")).toBeNull();
  });
});
