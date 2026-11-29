/**
 * Training targets: what the router answers, and the copies of the splits a target trains on.
 *
 * - The count target answers how many of the cheap tier's three samples were wrong ("0"–"3"); the
 *   binary target answers "1" when at least the cut (1 or 2) were wrong; the strings target keeps
 *   the labeled answer.
 * - Another target trains on a copy of the training split and validates on a copy of the
 *   validation split, each with its answers rewritten; the run's own splits are never changed,
 *   and the copies are never mistaken for splits.
 * - Each target scores over its own labels: the count's from the first token, as k/3.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { trainingDataset } from "../workbenches/router_lab/lib/balance.js";
import { datasetNames } from "../workbenches/router_lab/lib/recipes.js";
import { mapAnswer, targetLabels } from "../workbenches/router_lab/lib/targets.js";

const count = { target: "count", binaryCut: 1 } as const;

describe("a target's answers", () => {
  it("counts the wrong samples, or says whether enough were wrong", () => {
    expect(["0.00", "0.33", "0.67", "1.00"].map((a) => mapAnswer(a, count))).toEqual(["0", "1", "2", "3"]);
    expect(["0.00", "0.33", "0.67", "1.00"].map((a) => mapAnswer(a, { target: "binary", binaryCut: 1 }))).toEqual(["0", "1", "1", "1"]);
    expect(["0.00", "0.33", "0.67", "1.00"].map((a) => mapAnswer(a, { target: "binary", binaryCut: 2 }))).toEqual(["0", "0", "1", "1"]);
    expect(mapAnswer("0.67", { target: "strings", binaryCut: 1 })).toBe("0.67");
    expect(() => mapAnswer("maybe", count)).toThrow();
  });

  it("scores over its own labels and values", () => {
    expect(targetLabels(count)).toEqual({ labels: ["0", "1", "2", "3"], values: [0, 1 / 3, 2 / 3, 1], firstToken: true });
    expect(targetLabels({ target: "binary", binaryCut: 2 })).toEqual({ labels: ["0", "1"], values: [0, 1], firstToken: true });
    expect(targetLabels({ target: "strings", binaryCut: 1 }).firstToken).toBe(false);
  });
});

describe("the copies a target trains on", () => {
  function run() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "router-lab-target-"));
    const lf = path.join(dir, "llamafactory");
    fs.mkdirSync(lf, { recursive: true });
    const columns = { prompt: "instruction", query: "input", response: "output" };
    const info = Object.fromEntries(["router_train", "router_val", "router_test"].map((n) => [n, { file_name: `${n}.json`, columns }]));
    fs.writeFileSync(path.join(lf, "dataset_info.json"), JSON.stringify(info));
    const rows = (outs: string[]) => JSON.stringify(outs.map((output, i) => ({ id: `q${i}`, instruction: "Rate it.", input: `q${i}`, output })));
    fs.writeFileSync(path.join(lf, "router_train.json"), rows(["0.00", "0.00", "0.00", "0.67", "1.00"]));
    fs.writeFileSync(path.join(lf, "router_val.json"), rows(["0.33", "0.00"]));
    fs.writeFileSync(path.join(lf, "router_test.json"), rows(["1.00"]));
    return { dir, lf, info, names: datasetNames(info)! };
  }
  const read = (file: string) => JSON.parse(fs.readFileSync(file, "utf8"));

  it("rewrites the training and validation answers into copies, and leaves the splits alone", () => {
    const r = run();
    const before = ["router_train.json", "router_val.json", "router_test.json"].map((f) => fs.readFileSync(path.join(r.lf, f), "utf8"));
    const d = trainingDataset(r.dir, r.info, r.names, { ratio: null, target: count }, true);
    expect(d).toMatchObject({ dataset: "router_train_count", rowsAfter: 5, val: { dataset: "router_val_count" } });
    expect(read(path.join(r.lf, "router_train_count.json")).map((x: { output: string }) => x.output)).toEqual(["0", "0", "0", "2", "3"]);
    expect(read(path.join(r.lf, "router_val_count.json")).map((x: { output: string }) => x.output)).toEqual(["1", "0"]);
    expect(["router_train.json", "router_val.json", "router_test.json"].map((f) => fs.readFileSync(path.join(r.lf, f), "utf8"))).toEqual(before);
    const info = read(path.join(r.lf, "dataset_info.json"));
    expect(datasetNames(info)).toEqual({ train: "router_train", val: "router_val", test: "router_test" });
  });

  it("repeats the target's rare labels when balancing as well", () => {
    const r = run();
    const d = trainingDataset(r.dir, r.info, r.names, { ratio: 1, target: { target: "binary", binaryCut: 1 } }, true);
    // Binary at a cut of 1: three 0s and two 1s, so one 1 is repeated.
    expect(d).toMatchObject({ dataset: "router_train_binary1_oversample_r100", rowsBefore: 5, rowsAfter: 6, val: { dataset: "router_val_binary1" } });
    expect(d.byLabel).toEqual([
      { label: "0", rows: 3, repeated: 0 },
      { label: "1", rows: 2, repeated: 1 },
    ]);
  });
});
