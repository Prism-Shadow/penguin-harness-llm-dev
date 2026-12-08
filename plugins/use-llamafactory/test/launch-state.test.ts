/**
 * A checklist's values as the user edits them.
 *
 * Given a checklist opened from a draft (an AI turn's, or a run's own for Retrain),
 * when the user changes a row, the name, the GPUs or the whole YAML,
 * then the confirm sends exactly what is on screen: the one field changed in the YAML and every
 * other key kept, the template following the model, a name that follows the model until the user
 * types one, and the first free GPU when the draft named none.
 */
import { describe, expect, it } from "vitest";
import { readForm } from "../workbenches/llamaboard/ui/config-form.js";
import { cardValues, editField, editGpus, editName, editYaml, isCardState, openCard } from "../workbenches/llamaboard/ui/launch-state.js";
import { FORM_YAML } from "./helpers.js";

const NO_RUNS = new Set<string>();

describe("a checklist opened from a draft", () => {
  it("confirms the draft as it is when nothing is changed", () => {
    const card = openCard("a-1", { yaml: FORM_YAML, name: "router-lora", gpus: [1] }, 0);
    expect(cardValues(card, NO_RUNS)).toEqual({ yaml: FORM_YAML, name: "router-lora", gpus: [1] });
  });

  it("takes the first free GPU, and a name from the model made free against the runs there are, when the draft has neither", () => {
    const card = openCard("a-1", { yaml: FORM_YAML, name: "", gpus: [] }, 1);
    expect(cardValues(card, new Set(["qwen3.5-0.8b-lora"]))).toMatchObject({ name: "qwen3.5-0.8b-lora-2", gpus: [1] });
  });
});

describe("an edit", () => {
  it("changes that one value in the YAML and keeps every other key, one added by hand included", () => {
    const yaml = `${FORM_YAML}warmup_ratio: 0.1\n`;
    const card = editField(openCard("a-1", { yaml, name: "router-lora", gpus: [0] }, 0), "maxSteps", "12");
    const sent = cardValues(card, NO_RUNS).yaml;
    expect(readForm(sent)).toMatchObject({ maxSteps: "12", model: "Qwen/Qwen3.5-0.8B", loraRank: "16", dataset: "<builtin>:alpaca_en_demo" });
    expect(sent).toContain("warmup_ratio: 0.1");
  });

  it("takes the new model's template along", () => {
    const card = editField(openCard("a-1", { yaml: FORM_YAML, name: "router-lora", gpus: [0] }, 0), "model", "meta-llama/Llama-3.2-1B-Instruct");
    expect(readForm(card.yaml)).toMatchObject({ model: "meta-llama/Llama-3.2-1B-Instruct", template: "llama3" });
  });

  it("keeps a name the user typed, and gives the name back to the model once it is cleared", () => {
    const typed = editName(openCard("a-1", { yaml: FORM_YAML, name: "", gpus: [0] }, 0), " router-12 ");
    expect(cardValues(editField(typed, "model", "Qwen/Qwen3.5-2B"), NO_RUNS).name).toBe("router-12");
    const cleared = editName(typed, "");
    expect(cardValues(editField(cleared, "model", "Qwen/Qwen3.5-2B"), NO_RUNS).name).toBe("qwen3.5-2b-lora");
  });

  it("sends the GPUs picked and a YAML typed whole", () => {
    const card = editYaml(editGpus(openCard("a-1", { yaml: FORM_YAML, name: "router-lora", gpus: [0] }, 0), [0, 1]), FORM_YAML.replace("lora_rank: 16", "lora_rank: 8"));
    const sent = cardValues(card, NO_RUNS);
    expect(sent.gpus).toEqual([0, 1]);
    expect(readForm(sent.yaml).loraRank).toBe("8");
  });

  it("is kept across a reload, and what an older page stored reads as no edit", () => {
    const card = editField(openCard("a-1", { yaml: FORM_YAML, name: "router-lora", gpus: [0] }, 0), "maxSteps", "12");
    expect(isCardState(JSON.parse(JSON.stringify(card)))).toBe(true);
    expect(isCardState({ yaml: FORM_YAML, name: "", nameAuto: true, gpus: [0], origin: null, marks: [] })).toBe(false);
  });
});
