/**
 * The checklist's rows, and which card of a conversation is the one to confirm.
 *
 * Given a conversation's turns and a checklist's values,
 * when the page lays the card out,
 * then a full fine-tune has no LoRA rank row, a number LlamaFactory would not take is flagged on
 * its row before the handler is asked, a problem the handler found lands on the row that changes
 * it, a row the user changed from the Agent's checklist is told apart however its value is
 * spelled, and only the newest finished checklist can be edited and confirmed.
 */
import { describe, expect, it } from "vitest";
import { cardModes, changedRows, numberIssues, rateHint, rowOf, rowsFor, staleReasons } from "../workbenches/llamaboard/ui/checklist.js";
import type { CardTurn } from "../workbenches/llamaboard/ui/checklist.js";
import { applyField } from "../workbenches/llamaboard/ui/config-form.js";
import { FORM_YAML } from "./helpers.js";

const turn = (key: string, o: Partial<CardTurn> = {}): CardTurn => ({ key, status: "completed", hasDraft: true, started: false, ...o });

describe("the rows the user changed from the Agent's checklist", () => {
  const agent = { yaml: FORM_YAML, name: "router-lora", gpus: [0, 1] };

  it("are none while the values are the Agent's, whatever their spelling: numbers by value, GPUs in any order", () => {
    const same = { yaml: FORM_YAML.replace("learning_rate: 1.0e-4", "learning_rate: 0.0001"), name: "router-lora", gpus: [1, 0] };
    expect(changedRows(agent, same).size).toBe(0);
  });

  it("are exactly the rows whose value the user changed", () => {
    const yaml = applyField(applyField(FORM_YAML, "maxSteps", "12"), "stage", "dpo");
    expect([...changedRows(agent, { yaml, name: "router-12", gpus: [0, 1] })].sort()).toEqual(["length", "method", "name"]);
    expect([...changedRows(agent, { ...agent, yaml: applyField(FORM_YAML, "budget", "epochs") })]).toEqual(["length"]);
  });

  it("leave the name alone when the Agent gave none, since the page filled it", () => {
    expect(changedRows({ ...agent, name: "" }, { ...agent, name: "qwen3.5-0.8b-sft-lora" }).size).toBe(0);
  });
});

describe("the rows", () => {
  it("show LoRA rank for a LoRA run only", () => {
    expect(rowsFor(FORM_YAML)).toContain("loraRank");
    expect(rowsFor(applyField(FORM_YAML, "method", "full"))).not.toContain("loraRank");
  });

  it("flag a learning rate that is not above 0 and steps that are not whole, and leave a batch size left out alone", () => {
    const yaml = applyField(applyField(FORM_YAML, "maxSteps", "12.5"), "learningRate", "0");
    expect(numberIssues(yaml)).toEqual([
      { row: "learningRate", field: "learningRate", whole: false },
      { row: "length", field: "maxSteps", whole: true },
    ]);
    expect(numberIssues(FORM_YAML)).toEqual([]);
  });

  it("put a problem the handler found on the row that changes it, and one no row changes under the card", () => {
    expect(rowOf({ code: "run_exists", value: "router-12" })).toBe("name");
    expect(rowOf({ code: "unknown_gpu", value: "7" })).toBe("gpu");
    expect(rowOf({ code: "missing", key: "learning_rate" })).toBe("learningRate");
    expect(rowOf({ code: "syntax", line: 3 })).toBeNull();
  });
});

describe("which card is live", () => {
  it("is the newest finished checklist; a started one stays read-only and older ones fold away", () => {
    const modes = cardModes([turn("a-1", { started: true }), turn("a-2"), turn("a-3")]);
    expect([...modes]).toEqual([
      ["a-1", "started"],
      ["a-2", "older"],
      ["a-3", "live"],
    ]);
  });

  it("is none while the newest turn is still answering, and passes over a turn that failed", () => {
    expect([...cardModes([turn("a-1"), turn("a-2", { status: "running", hasDraft: false })]).values()]).toEqual(["older"]);
    expect(cardModes([turn("a-1"), turn("a-2", { status: "failed", hasDraft: false })]).get("a-1")).toBe("live");
  });

  it("is none once the newest checklist has started its run", () => {
    expect([...cardModes([turn("a-1"), turn("a-2", { started: true })]).values()]).toEqual(["older", "started"]);
  });
});

describe("the hint under the learning rate", () => {
  const rate = (yaml: string, lr: string) => yaml.replace("learning_rate: 1.0e-4", `learning_rate: ${lr}`);
  const full = FORM_YAML.replace("finetuning_type: lora", "finetuning_type: full");

  it("warns when the rate is outside the method's usual range, too low or too high, for LoRA and for a full fine-tune", () => {
    expect([rateHint(rate(FORM_YAML, "1.0e-6")), rateHint(FORM_YAML), rateHint(rate(FORM_YAML, "1.0e-2"))]).toEqual(["lora_low", null, "lora_high"]);
    expect([rateHint(rate(full, "1.0e-7")), rateHint(rate(full, "1.0e-5")), rateHint(rate(full, "1.0e-4"))]).toEqual(["full_low", null, "full_high"]);
  });

  it("reads a config that names no method as LoRA, LlamaFactory's default, and says nothing for another method or no rate", () => {
    const none = rate(FORM_YAML, "1.0e-2").replace("finetuning_type: lora\n", "");
    expect(rateHint(none)).toBe("lora_high");
    expect(rateHint(rate(FORM_YAML.replace("finetuning_type: lora", "finetuning_type: freeze"), "1.0e-2"))).toBeNull();
    expect(rateHint(FORM_YAML.replace("learning_rate: 1.0e-4\n", ""))).toBeNull();
  });
});

describe("the Agent's reasons after a method switch", () => {
  const agent = { yaml: FORM_YAML, name: "router-lora", gpus: [0] };

  it("drop the learning rate's and the rank's, written for the other method, once the user switches LoRA and full", () => {
    const switched = { ...agent, yaml: applyField(FORM_YAML, "method", "full", { pinned: new Set(["learning_rate"]) }) };
    expect([...staleReasons(agent, switched)].sort()).toEqual(["learningRate", "loraRank"]);
    // The rate row itself did not change: without the switch its reason would still show.
    expect(changedRows(agent, switched).has("learningRate")).toBe(false);
  });

  it("keep them for any other change, the training stage included", () => {
    expect(staleReasons(agent, { ...agent, yaml: applyField(FORM_YAML, "stage", "dpo") }).size).toBe(0);
    expect(staleReasons(agent, { ...agent, yaml: applyField(FORM_YAML, "maxSteps", "12") }).size).toBe(0);
  });
});
