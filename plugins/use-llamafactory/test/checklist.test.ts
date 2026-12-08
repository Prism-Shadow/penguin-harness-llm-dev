/**
 * The checklist's rows, and which card of a conversation is the one to confirm.
 *
 * Given a conversation's turns and a checklist's values,
 * when the page lays the card out,
 * then a full fine-tune has no LoRA rank row, a number LlamaFactory would not take is flagged on
 * its row before the handler is asked, a problem the handler found lands on the row that changes
 * it, and only the newest finished checklist can be edited and confirmed.
 */
import { describe, expect, it } from "vitest";
import { cardModes, numberIssues, rowOf, rowsFor } from "../workbenches/llamaboard/ui/checklist.js";
import type { CardTurn } from "../workbenches/llamaboard/ui/checklist.js";
import { applyField } from "../workbenches/llamaboard/ui/config-form.js";
import { FORM_YAML } from "./helpers.js";

const turn = (key: string, o: Partial<CardTurn> = {}): CardTurn => ({ key, status: "completed", hasDraft: true, started: false, ...o });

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
