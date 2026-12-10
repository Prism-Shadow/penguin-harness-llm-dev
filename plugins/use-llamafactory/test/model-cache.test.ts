/**
 * Whether a run's model is already downloaded, for the checklist's estimate note.
 *
 * Given a model cache in Hugging Face's layout,
 * when the checklist asks about the draft's model,
 * then a model with a downloaded revision reads as there, one with no folder (or an empty
 * revision, or no cache folder yet) as still to come down, and a name that is no Hub id, or no
 * known cache, as unknown.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { modelCached } from "../workbenches/llamaboard/lib/model-cache.js";
import { tempDir } from "./helpers.js";

describe("a model in the cache", () => {
  it("is there once a revision of it has files, and still to come down otherwise", () => {
    const cache = tempDir("lf-hf-");
    expect(modelCached(cache, "Qwen/Qwen3.5-0.8B")).toBe(false);
    const rev = path.join(cache, "hub", "models--Qwen--Qwen3.5-0.8B", "snapshots", "abc123");
    fs.mkdirSync(rev, { recursive: true });
    expect(modelCached(cache, "Qwen/Qwen3.5-0.8B")).toBe(false);
    fs.writeFileSync(path.join(rev, "config.json"), "{}");
    expect(modelCached(cache, "Qwen/Qwen3.5-0.8B")).toBe(true);
    expect(modelCached(cache, "Qwen/Qwen3.5-2B")).toBe(false);
  });

  it("cannot be told for a name that is no Hub id or without a cache", () => {
    expect(modelCached(tempDir("lf-hf-"), "/models/qwen")).toBeNull();
    expect(modelCached(null, "Qwen/Qwen3.5-0.8B")).toBeNull();
  });
});
