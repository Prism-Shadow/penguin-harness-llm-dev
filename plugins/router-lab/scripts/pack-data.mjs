#!/usr/bin/env node
// Copies the bundled dataset snapshot from the repository's data/router-lab/ into this package's
// data/, which `files` ships: the LlamaFactory files, the outcomes, stats.json, the labeled and
// candidate files the per-source table and the replay read, the labeling's sampling settings
// (answer.json, which the replay sends again), the baseline metrics and the README.
// answers.jsonl and raw/ stay behind: the outcomes already carry what evaluation replays.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const pkg = path.resolve(here, "..");
const source = path.resolve(process.argv[2] ?? path.join(pkg, "..", "..", "data", "router-lab"));
const target = path.join(pkg, "data");

const KEEP_FILES = ["README.md", "stats.json", "answer.json", "labeled.jsonl", "candidates.jsonl", "outcomes_test.jsonl", "outcomes_val.jsonl"];
const KEEP_DIRS = ["llamafactory", "metrics"];

if (!fs.existsSync(path.join(source, "llamafactory", "dataset_info.json"))) {
  console.error(`pack-data: ${source} has no llamafactory/dataset_info.json; nothing to bundle`);
  process.exit(1);
}
fs.rmSync(target, { recursive: true, force: true });
fs.mkdirSync(target, { recursive: true });
let files = 0;
let bytes = 0;
const copy = (from, to) => {
  const stat = fs.lstatSync(from);
  if (!stat.isFile()) return;
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.copyFileSync(from, to);
  files++;
  bytes += stat.size;
};
for (const file of KEEP_FILES) if (fs.existsSync(path.join(source, file))) copy(path.join(source, file), path.join(target, file));
for (const dir of KEEP_DIRS) {
  const from = path.join(source, dir);
  if (!fs.existsSync(from)) continue;
  for (const entry of fs.readdirSync(from, { withFileTypes: true }))
    if (entry.isFile()) copy(path.join(from, entry.name), path.join(target, dir, entry.name));
}
console.log(`pack-data: ${files} files, ${(bytes / 1024 / 1024).toFixed(2)} MiB from ${path.relative(pkg, source)} into data/`);
