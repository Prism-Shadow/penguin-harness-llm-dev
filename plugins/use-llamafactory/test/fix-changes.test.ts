/**
 * The keys a diagnosis's fix changed, which its checklist keeps when another row changes.
 *
 * Given the config a failed run ran with and the fix the Agent drafted,
 * when the handler compares them,
 * then the keys the fix sets to a new value, or adds, are the changed ones; a number spelled
 * differently, a key the fix drops and the folders the workbench sets are not.
 */
import { describe, expect, it } from "vitest";
import { changedKeys } from "../workbenches/llamaboard/lib/fix-changes.js";
import { FORM_YAML } from "./helpers.js";

describe("the keys a fix changed", () => {
  const ran = `${FORM_YAML}output_dir: /runs/broken\ndataset_dir: /data\nwarmup_ratio: 0.1\n`;

  it("are the keys set to a new value or added, compared by value for numbers", () => {
    const fix = FORM_YAML.replace("lora_rank: 16", "lora_rank: 8").replace("learning_rate: 1.0e-4", "learning_rate: 0.0001") + "gradient_checkpointing: true\n";
    expect(changedKeys(ran, fix)).toEqual(["gradient_checkpointing", "lora_rank"]);
  });

  it("are none for a fix that only drops a key or moves the folders", () => {
    expect(changedKeys(ran, `${FORM_YAML}output_dir: /runs/broken-2\ndataset_dir: <datasets>\n`)).toEqual([]);
  });
});
