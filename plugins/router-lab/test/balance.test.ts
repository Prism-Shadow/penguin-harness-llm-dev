/**
 * Rare-label oversampling for a training run.
 *
 * - Every label rarer than the most common one is repeated, cycling through its own rows in
 *   order, up to ⌈ratio × the most common label's count⌉; nothing is dropped and no row is made up.
 * - A label already at the target is left as it is, and a split that is already balanced comes
 *   back unchanged.
 * - The copy lives beside the training split under its own dataset_info entry; a preview writes
 *   nothing, and the validation and test splits are never touched.
 * - The copy's entry is never mistaken for a split of the run.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { balanceComment, balancedDataset, oversample } from "../workbenches/router_lab/lib/balance.js";
import { datasetNames } from "../workbenches/router_lab/lib/recipes.js";

const rows = (spec: Record<string, number>) =>
  Object.entries(spec).flatMap(([label, n]) => Array.from({ length: n }, (_, i) => ({ id: `${label}-${i}`, output: label })));

const countBy = (list: { output?: unknown }[]) =>
  list.reduce<Record<string, number>>((acc, row) => ({ ...acc, [String(row.output)]: (acc[String(row.output)] ?? 0) + 1 }), {});

describe("oversampling", () => {
  it("repeats every rare label up to the most common one's count at ratio 1", () => {
    const train = rows({ "0.00": 5, "0.33": 2, "1.00": 1 });
    const out = oversample(train, 1);
    expect(countBy(out.rows)).toEqual({ "0.00": 5, "0.33": 5, "1.00": 5 });
    expect(out.target).toBe(5);
    expect(out.byLabel).toEqual([
      { label: "0.00", rows: 5, repeated: 0 },
      { label: "0.33", rows: 2, repeated: 3 },
      { label: "1.00", rows: 1, repeated: 4 },
    ]);
  });

  it("keeps the rows in their order and appends copies that cycle through each label's own rows", () => {
    const train = rows({ "0.00": 3, "0.67": 2 });
    const out = oversample(train, 1);
    expect(out.rows.slice(0, train.length)).toEqual(train);
    expect(out.rows.slice(train.length).map((row) => row.id)).toEqual(["0.67-0"]);
    const three = oversample(rows({ "0.00": 6, "1.00": 2 }), 1);
    expect(three.rows.slice(8).map((row) => row.id)).toEqual(["1.00-0", "1.00-1", "1.00-0", "1.00-1"]);
  });

  it("lifts the rare labels only part of the way below ratio 1, and never trims a common one", () => {
    const out = oversample(rows({ "0.00": 55, "0.33": 9, "0.67": 10, "1.00": 30 }), 0.5);
    // ⌈0.5 × 55⌉ = 28: 0.33 and 0.67 rise to it, 1.00 is already above it and stays at 30.
    expect(out.target).toBe(28);
    expect(countBy(out.rows)).toEqual({ "0.00": 55, "0.33": 28, "0.67": 28, "1.00": 30 });
  });

  it("adds nothing to a split that is already balanced or has one label", () => {
    const even = rows({ "0.00": 3, "1.00": 3 });
    expect(oversample(even, 1).rows).toEqual(even);
    const single = rows({ "0.33": 4 });
    expect(oversample(single, 1).rows).toEqual(single);
    expect(oversample([], 1)).toEqual({ rows: [], byLabel: [], target: 0 });
  });

  it("makes up no row: every added row is one of the split's own, with its label", () => {
    const train = rows({ "0.00": 7, "0.33": 3, "1.00": 2 });
    const out = oversample(train, 0.8);
    for (const row of out.rows) expect(train).toContainEqual(row);
    expect(out.rows.length).toBe(train.length + out.byLabel.reduce((sum, l) => sum + l.repeated, 0));
  });
});

describe("the balanced copy in a run", () => {
  function runWith(train: object[]) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "router-lab-balance-"));
    const lf = path.join(dir, "llamafactory");
    fs.mkdirSync(lf, { recursive: true });
    const columns = { prompt: "instruction", query: "input", response: "output" };
    const info = Object.fromEntries(["router_train", "router_val", "router_test"].map((n) => [n, { file_name: `${n}.json`, columns }]));
    fs.writeFileSync(path.join(lf, "dataset_info.json"), JSON.stringify(info));
    fs.writeFileSync(path.join(lf, "router_train.json"), JSON.stringify(train));
    fs.writeFileSync(path.join(lf, "router_val.json"), JSON.stringify(rows({ "0.00": 2 })));
    fs.writeFileSync(path.join(lf, "router_test.json"), JSON.stringify(rows({ "1.00": 2 })));
    return { dir, lf, info, names: datasetNames(info)! };
  }
  const snapshot = (lf: string) => Object.fromEntries(fs.readdirSync(lf).sort().map((f) => [f, fs.readFileSync(path.join(lf, f), "utf8")]));

  it("counts what it would hold for a preview and writes nothing", () => {
    const run = runWith(rows({ "0.00": 4, "1.00": 1 }));
    const before = snapshot(run.lf);
    const b = balancedDataset(run.dir, run.info, run.names, 1, false);
    expect(b).toMatchObject({ dataset: "router_train_oversample_r100", rowsBefore: 5, rowsAfter: 8 });
    expect(snapshot(run.lf)).toEqual(before);
  });

  it("writes the copy and its entry beside the training split, and leaves validation and test as they were", () => {
    const run = runWith(rows({ "0.00": 4, "0.33": 2, "1.00": 1 }));
    const before = snapshot(run.lf);
    const b = balancedDataset(run.dir, run.info, run.names, 1, true);

    const copy = JSON.parse(fs.readFileSync(path.join(run.lf, b.file), "utf8"));
    expect(countBy(copy)).toEqual({ "0.00": 4, "0.33": 4, "1.00": 4 });
    const info = JSON.parse(fs.readFileSync(path.join(run.lf, "dataset_info.json"), "utf8"));
    expect(info[b.dataset]).toEqual({ ...run.info.router_train, file_name: b.file });
    for (const split of ["router_train", "router_val", "router_test"]) expect(info[split]).toEqual(run.info[split]);
    for (const file of ["router_train.json", "router_val.json", "router_test.json"]) expect(fs.readFileSync(path.join(run.lf, file), "utf8")).toBe(before[file]);
    // The copy's entry is not a split: the run still trains, validates and tests on its own.
    expect(datasetNames(info)).toEqual({ train: "router_train", val: "router_val", test: "router_test" });
  });

  it("is rebuilt from the current training split, one copy per ratio", () => {
    const run = runWith(rows({ "0.00": 4, "1.00": 1 }));
    const full = balancedDataset(run.dir, run.info, run.names, 1, true);
    const half = balancedDataset(run.dir, JSON.parse(fs.readFileSync(path.join(run.lf, "dataset_info.json"), "utf8")), run.names, 0.5, true);
    expect(half.dataset).not.toBe(full.dataset);
    expect(half.rowsAfter).toBe(6);
    fs.writeFileSync(path.join(run.lf, "router_train.json"), JSON.stringify(rows({ "0.00": 2, "1.00": 2 })));
    expect(balancedDataset(run.dir, run.info, run.names, 1, true).rowsAfter).toBe(4);
  });

  it("refuses a run whose training split cannot be read", () => {
    const run = runWith([]);
    expect(() => balancedDataset(run.dir, run.info, run.names, 1, false)).toThrow(/could not be read/);
  });

  it("describes the change label by label for the YAML's head", () => {
    const run = runWith(rows({ "0.00": 4, "0.33": 2, "1.00": 1 }));
    const text = balanceComment(balancedDataset(run.dir, run.info, run.names, 1, false), "router_train");
    expect(text.split("\n").every((line) => line === "" || line.startsWith("#"))).toBe(true);
    expect(text).toMatch(/0\.33\s+2\s+\+2/);
    expect(text).toMatch(/1\.00\s+1\s+\+3/);
    expect(text).toContain("7 -> 12 rows; validation and test unchanged");
  });
});
