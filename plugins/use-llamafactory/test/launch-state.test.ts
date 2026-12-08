/**
 * The launch page's draft.
 *
 * Given the plan the launch page holds,
 * when an AI configuration, a Retrain or an AI fix arrives, or the user edits the plan,
 * then a new draft replaces the form whole and marks what the AI changed, the user's edit clears
 * the marks it touches, and an AI draft fills the form once: neither reopening the page nor a late
 * answer the user has moved past ever brings it back.
 */
import { describe, expect, it } from "vitest";
import { applyField, readForm } from "../workbenches/llamaboard/ui/config-form.js";
import { editState, freshState, resetState, takeDraft } from "../workbenches/llamaboard/ui/launch-state.js";
import type { LaunchState } from "../workbenches/llamaboard/ui/launch-state.js";

const start = (): LaunchState => freshState([0]);

/** An AI configuration: the user's support chats instead of the demo, 2 epochs, on GPU 1. */
function aiDraft(base: LaunchState) {
  let yaml = applyField(base.yaml, "dataset", "<datasets>:support_chats");
  yaml = applyField(yaml, "epochs", "2");
  return { yaml, name: "qwen-support-lora", gpus: [1] };
}

describe("a new AI draft", () => {
  it("replaces the form and marks the fields it changed", () => {
    const before = start();
    const after = takeDraft(before, aiDraft(before), { kind: "ai", assist: "a-1" });
    expect(readForm(after.yaml)).toMatchObject({ dataset: "<datasets>:support_chats", epochs: "2" });
    expect(after).toMatchObject({ name: "qwen-support-lora", nameAuto: false, gpus: [1], origin: { kind: "ai", assist: "a-1" } });
    expect(after.marks.sort()).toEqual(["dataset", "gpu", "length", "name"]);
  });

  it("never fills the form twice: taken again, it changes nothing", () => {
    const once = takeDraft(start(), aiDraft(start()), { kind: "ai", assist: "a-1" });
    const edited = editState(once, { yaml: applyField(once.yaml, "dataset", "<builtin>:identity") });
    expect(takeDraft(edited, aiDraft(start()), { kind: "ai", assist: "a-1" })).toBe(edited);
  });

  it("from an assist the user moved past (a fix was taken since) never fills the form", () => {
    const fixed = takeDraft(start(), { yaml: applyField(start().yaml, "dataset", "<builtin>:identity"), name: "broken-2", gpus: [1] }, { kind: "fix", assist: "a-2" }, "a-1");
    const late = takeDraft(fixed, aiDraft(start()), { kind: "ai", assist: "a-1" });
    expect(late).toBe(fixed);
    expect(readForm(late.yaml).dataset).toBe("<builtin>:identity");
  });

  it("from a newer assist replaces an older AI draft, keeping its unedited marks", () => {
    const first = takeDraft(start(), aiDraft(start()), { kind: "ai", assist: "a-1" });
    const second = takeDraft(first, { yaml: applyField(first.yaml, "model", "Qwen/Qwen3.5-2B"), name: "", gpus: [] }, { kind: "ai", assist: "a-3" });
    expect(readForm(second.yaml).model).toBe("Qwen/Qwen3.5-2B");
    expect(second).toMatchObject({ origin: { kind: "ai", assist: "a-3" }, nameAuto: true, gpus: [1] });
    // What the first draft set and the user left alone stays marked beside what the second changed.
    expect(second.marks).toEqual(expect.arrayContaining(["model", "dataset", "length"]));
  });
});

describe("the user's edits", () => {
  it("clear the marks of what they change, and only those", () => {
    const ai = takeDraft(start(), aiDraft(start()), { kind: "ai", assist: "a-1" });
    const edited = editState(ai, { yaml: applyField(ai.yaml, "epochs", "4") });
    expect(edited.marks.sort()).toEqual(["dataset", "gpu", "name"]);
    expect(editState(edited, { gpus: [0] }).marks.sort()).toEqual(["dataset", "name"]);
  });
});

describe("Retrain and reset", () => {
  it("Retrain replaces the form with the run's config and marks nothing", () => {
    const retrain = takeDraft(start(), { yaml: applyField(start().yaml, "loraRank", "8"), name: "qwen-lora-2", gpus: [1] }, { kind: "run", run: "qwen-lora" });
    expect(retrain).toMatchObject({ name: "qwen-lora-2", gpus: [1], origin: { kind: "run", run: "qwen-lora" }, marks: [] });
    expect(readForm(retrain.yaml).loraRank).toBe("8");
  });

  it("reset goes back to the defaults but keeps the GPUs and remembers what was taken", () => {
    const ai = takeDraft(start(), aiDraft(start()), { kind: "ai", assist: "a-1" });
    const reset = resetState(ai);
    expect(reset).toMatchObject({ yaml: freshState().yaml, gpus: [1], origin: null, marks: [] });
    expect(takeDraft(reset, aiDraft(start()), { kind: "ai", assist: "a-1" })).toBe(reset);
  });
});
