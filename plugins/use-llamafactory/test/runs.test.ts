/**
 * The workbench's read routes over a runs root, as the page and the Skill's helper call them.
 *
 * Given LlamaFactory output_dirs under the runs root in the states a run passes through — runs
 * the Agent started from its shell, which the workbench knows only by their files —
 * when the page asks for the runs, a run's curves, config, results or log,
 * then it gets what the files say, and nothing outside the runs root, nothing behind a link, and
 * no write of any kind.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { logLine, NOW, Studio, tempDir } from "./helpers.js";

const MIN = 60_000;

const CONFIG = [
  "### model",
  "model_name_or_path: Qwen/Qwen3.5-0.8B  # downloaded by LlamaFactory",
  "stage: sft",
  "finetuning_type: lora",
  'dataset: "alpaca_en_demo"',
  "template: qwen3_5",
  "lora_target:",
  "  - q_proj",
  "output_dir: /runs/demo",
].join("\n");

describe("the paths route", () => {
  it("names the work folder and its runs, datasets and drafts folders, so the Agent never works a path out itself", async () => {
    const runs = new Studio();
    expect(await runs.get("/paths")).toEqual({
      status: 200,
      body: { workDir: runs.dataDir, runsRoot: runs.runsRoot, datasetsDir: runs.datasetsDir, draftsDir: runs.draftsDir },
    });
  });
});

describe("the runs table", () => {
  it("is empty for a new runs root", async () => {
    const runs = new Studio();
    expect((await runs.get("/runs")).body).toEqual({ runsRoot: runs.runsRoot, runs: [] });
  });

  it("shows a run that is training: model, stage, method from its YAML, step, latest loss, best eval loss", async () => {
    const runs = new Studio();
    runs.write("demo", "config.yaml", CONFIG, 5 * MIN);
    runs.write(
      "demo",
      "trainer_log.jsonl",
      [
        logLine(1, 30, { loss: 2.5, lr: 1e-5, epoch: 0.1 }),
        logLine(2, 30, { loss: 2.1, lr: 2e-5, epoch: 0.2 }),
        logLine(2, 30, { eval_loss: 2.3, epoch: 0.2 }),
        logLine(3, 30, { loss: 1.9, lr: 3e-5, epoch: 0.3 }),
        logLine(4, 30, { eval_loss: 2.0, epoch: 0.4 }),
        '{"current_steps": 5, "total_st', // still being written
      ].join("\n"),
      10_000,
    );
    const [run] = (await runs.get("/runs")).body.runs;
    expect(run).toMatchObject({
      name: "demo",
      status: "running",
      model: "Qwen/Qwen3.5-0.8B",
      stage: "sft",
      finetuningType: "lora",
      dataset: "alpaca_en_demo",
      template: "qwen3_5",
      step: 4,
      totalSteps: 30,
      latestLoss: 1.9,
      bestEvalLoss: 2.0,
      remaining: "0:01:30",
      files: { config: true, trainerLog: true, results: false, predictions: false, log: false },
    });
    expect(run.updatedAt).toBe(new Date(NOW - 10_000).toISOString());
  });

  it("lists the most recently written run first", async () => {
    const runs = new Studio();
    runs.write("older", "trainer_log.jsonl", `${logLine(1, 2, { loss: 1 })}\n`, 30 * MIN);
    runs.write("newer", "trainer_log.jsonl", `${logLine(1, 2, { loss: 1 })}\n`, 1 * MIN);
    expect((await runs.get("/runs")).body.runs.map((r: { name: string }) => r.name)).toEqual(["newer", "older"]);
  });

  it("calls a run done once its results are written, and a run that started over in the same folder running again", async () => {
    const runs = new Studio();
    runs.write("demo", "trainer_log.jsonl", `${logLine(30, 30, { loss: 0.4 })}\n${logLine(30, 30)}\n`, 3 * MIN);
    runs.write("demo", "all_results.json", JSON.stringify({ train_loss: 0.6, epoch: 3 }), 2 * MIN);
    expect((await runs.get("/runs/demo")).body.run).toMatchObject({ status: "done", statusDetail: "all_results.json", remaining: null });

    // overwrite_output_dir: LlamaFactory deletes the trainer log and starts a new one; the old results stay.
    fs.rmSync(path.join(runs.runsRoot, "demo", "trainer_log.jsonl"));
    runs.write("demo", "trainer_log.jsonl", `${logLine(1, 30, { loss: 2.4 })}\n`, 0);
    expect((await runs.get("/runs/demo")).body.run).toMatchObject({ status: "running", step: 1, latestLoss: 2.4 });
  });

  it("keeps a run running while LlamaFactory still writes after its first results file (final evaluation, prediction)", async () => {
    const runs = new Studio();
    runs.write("demo", "trainer_log.jsonl", `${logLine(30, 30, { loss: 0.4 })}\n`, 5000);
    runs.write("demo", "train_results.json", JSON.stringify({ train_loss: 0.6 }), 4000);
    runs.write("demo", "running_log.txt", "***** Running Evaluation *****\n", 1000);
    expect((await runs.get("/runs/demo")).body.run.status).toBe("running");
    expect((await (await runs.at(60_000)).get("/runs/demo")).body.run).toMatchObject({ status: "done", statusDetail: "train_results.json" });
  });

  it("reads the exit marker the Skill's launch appends: status 0 is done, any other failed", async () => {
    const runs = new Studio();
    runs.write("ok", "running_log.txt", "training...\nllamafactory-cli exited with status 0\n", 1000);
    runs.write("bad", "running_log.txt", "training...\nllamafactory-cli exited with status 137\n", 1000);
    expect((await runs.get("/runs/ok")).body.run).toMatchObject({ status: "done" });
    expect((await runs.get("/runs/bad")).body.run).toMatchObject({ status: "failed", statusDetail: "llamafactory-cli exited with status 137" });
  });

  it("calls a run failed when its log ends in an error and it has gone quiet, naming the error", async () => {
    const runs = new Studio();
    const log = [
      "[INFO|2026-12-03 11:58:00] llamafactory.data.loader:143 >> Loading dataset alpaca_en_demo.json...",
      "Traceback (most recent call last):",
      '  File "/app/src/llamafactory/data/loader.py", line 62, in _load_single_dataset',
      "[rank0]: ValueError: Undefined dataset my_data in dataset_info.json.",
    ].join("\n");
    runs.write("demo", "running_log.txt", log, 10_000);
    // Moments after the error the process may still be writing: not yet failed.
    expect((await runs.get("/runs/demo")).body.run.status).toBe("running");
    runs.write("demo", "running_log.txt", log, 2 * MIN);
    expect((await runs.get("/runs/demo")).body.run).toMatchObject({
      status: "failed",
      statusDetail: "ValueError: Undefined dataset my_data in dataset_info.json.",
    });
  });

  it("names CUDA out of memory as the reason a run failed", async () => {
    const runs = new Studio();
    runs.write(
      "oom",
      "running_log.txt",
      "step 3\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 31.36 GiB\n",
      MIN,
    );
    expect((await runs.get("/runs/oom")).body.run).toMatchObject({ status: "failed", statusDetail: expect.stringContaining("CUDA out of memory") });
  });

  it("calls a run stopped when nothing was written for ten minutes and there is neither a result nor an error", async () => {
    const runs = new Studio();
    runs.write("demo", "trainer_log.jsonl", `${logLine(7, 30, { loss: 1 })}\n`, 11 * MIN);
    expect((await runs.get("/runs/demo")).body.run).toMatchObject({ status: "stopped", step: 7, remaining: null });
  });

  it("reads a plain transformers run from its trainer_state.json and a LoRA adapter's base model", async () => {
    const runs = new Studio();
    runs.write("hf", "adapter_config.json", JSON.stringify({ base_model_name_or_path: "Qwen/Qwen3.5-0.8B" }), MIN);
    runs.write(
      "hf",
      "trainer_state.json",
      JSON.stringify({ global_step: 20, max_steps: 20, log_history: [{ step: 10, loss: 1.2, grad_norm: 3 }, { step: 20, loss: 0.9, eval_loss: 1.1 }] }),
      MIN,
    );
    runs.write("hf", "train_results.json", JSON.stringify({ train_loss: 1.05 }), MIN);
    expect((await runs.get("/runs/hf")).body.run).toMatchObject({
      status: "done",
      model: "Qwen/Qwen3.5-0.8B",
      finetuningType: "lora",
      step: 20,
      totalSteps: 20,
      latestLoss: 0.9,
      bestEvalLoss: 1.1,
    });
  });
});

describe("a run's curves", () => {
  it("answer the loss, eval loss and learning rate per step, with the gradient norm from the newest checkpoint", async () => {
    const runs = new Studio();
    runs.write(
      "demo",
      "trainer_log.jsonl",
      [logLine(1, 4, { loss: 2, lr: 1e-4, epoch: 0.25 }), logLine(2, 4, { loss: 1.5, lr: 9e-5, epoch: 0.5 }), logLine(2, 4, { eval_loss: 1.7, epoch: 0.5 })].join("\n") + "\n",
    );
    runs.write("demo", "checkpoint-1/trainer_state.json", JSON.stringify({ global_step: 1, log_history: [{ step: 1, loss: 2, grad_norm: 9 }] }));
    runs.write(
      "demo",
      "checkpoint-2/trainer_state.json",
      JSON.stringify({ global_step: 2, log_history: [{ step: 1, loss: 2, grad_norm: 4.5 }, { step: 2, loss: 1.5, grad_norm: 3.25 }] }),
    );
    const curves = (await runs.get("/runs/demo/curves")).body;
    expect(curves).toMatchObject({ run: "demo", totalSteps: 4, downsampled: false, truncated: false });
    expect(curves.points).toEqual([
      { step: 1, epoch: 0.25, loss: 2, evalLoss: null, lr: 1e-4, gradNorm: 4.5 },
      { step: 2, epoch: 0.5, loss: 1.5, evalLoss: 1.7, lr: 9e-5, gradNorm: 3.25 },
    ]);
  });

  it("take the gradient norm of steps after the newest checkpoint from the Trainer's printout in the log", async () => {
    const runs = new Studio();
    runs.write(
      "demo",
      "trainer_log.jsonl",
      [logLine(1, 3, { loss: 1.4899468421936035, epoch: 0.0222222 }), logLine(2, 3, { loss: 1.2009, epoch: 0.0444444 }), logLine(3, 3, { loss: 1.0, epoch: 0.0666667 })].join("\n") + "\n",
    );
    runs.write("demo", "checkpoint-1/trainer_state.json", JSON.stringify({ global_step: 1, log_history: [{ step: 1, loss: 1.4899468421936035, grad_norm: 3.5 }] }));
    runs.write(
      "demo",
      "running_log.txt",
      [
        "{'loss': '1.49', 'grad_norm': '9.99', 'learning_rate': '1e-05', 'epoch': '0.02222'}",
        " 67%|██████▋   | 2/3 [00:02<00:01,  1.18s/it]{'loss': '1.201', 'grad_norm': '1.921', 'learning_rate': '8.431e-05', 'epoch': '0.04444'}",
        "{'eval_loss': '1.318', 'eval_runtime': '1.73', 'epoch': '0.04444'}",
      ].join("\n"),
    );
    const points = (await runs.get("/runs/demo/curves")).body.points;
    // The checkpoint's exact value wins for its step; the printout fills the step after it; step 3 was never printed.
    expect(points.map((p: { gradNorm: number | null }) => p.gradNorm)).toEqual([3.5, 1.921, null]);
  });

  it("grow as LlamaFactory appends, a half-written line waiting for the next read", async () => {
    const runs = new Studio();
    runs.write("demo", "trainer_log.jsonl", `${logLine(1, 3, { loss: 2 })}\n{"current_steps": 2, "tot`);
    expect((await runs.get("/runs/demo/curves")).body.points.map((p: { step: number }) => p.step)).toEqual([1]);
    runs.append("demo", "trainer_log.jsonl", `al_steps": 3, "loss": 1.5}\n${logLine(3, 3, { loss: 1.2 })}\n`);
    expect((await runs.get("/runs/demo/curves")).body.points.map((p: { loss: number }) => p.loss)).toEqual([2, 1.5, 1.2]);
  });

  it("start over when the trainer log is replaced by a new run in the same folder", async () => {
    const runs = new Studio();
    runs.write("demo", "trainer_log.jsonl", [1, 2, 3].map((s) => logLine(s, 3, { loss: 3 - s / 2 })).join("\n") + "\n");
    expect((await runs.get("/runs/demo/curves")).body.points).toHaveLength(3);
    fs.rmSync(path.join(runs.runsRoot, "demo", "trainer_log.jsonl"));
    runs.write("demo", "trainer_log.jsonl", `${logLine(1, 10, { loss: 9 })}\n`);
    expect((await runs.get("/runs/demo/curves")).body.points).toMatchObject([{ step: 1, loss: 9 }]);
  });

  it("thin a long run's training points to the cap but keep every evaluation and the last step", async () => {
    const runs = new Studio();
    const lines: string[] = [];
    for (let s = 1; s <= 5000; s++) {
      lines.push(logLine(s, 5000, { loss: 1 / s }));
      if (s % 1000 === 0) lines.push(logLine(s, 5000, { eval_loss: 2 / s }));
    }
    runs.write("long", "trainer_log.jsonl", `${lines.join("\n")}\n`);
    const curves = (await runs.get("/runs/long/curves")).body;
    expect(curves.downsampled).toBe(true);
    expect(curves.points.length).toBeLessThanOrEqual(2000 + 5);
    expect(curves.points.filter((p: { evalLoss: number | null }) => p.evalLoss !== null)).toHaveLength(5);
    expect(curves.points.at(-1).step).toBe(5000);
  });
});

describe("a run's config, results and log", () => {
  it("answer the YAML the run was started with", async () => {
    const runs = new Studio();
    runs.write("demo", "config.yaml", CONFIG);
    expect((await runs.get("/runs/demo/config")).body).toEqual({ run: "demo", file: "config.yaml", text: CONFIG, truncated: false });
  });

  it("fall back to the training_args.yaml LlamaBoard saves, and say when there is no YAML at all", async () => {
    const runs = new Studio();
    runs.write("board", "training_args.yaml", "stage: sft\n");
    runs.dir("bare");
    expect((await runs.get("/runs/board/config")).body).toMatchObject({ file: "training_args.yaml", text: "stage: sft\n" });
    expect((await runs.get("/runs/bare/config")).body).toEqual({ run: "bare", file: null, text: null, truncated: false });
  });

  it("answer every metrics file and the first predictions with the total count", async () => {
    const runs = new Studio();
    runs.write("pred", "predict_results.json", JSON.stringify({ "predict_bleu-4": 41.2, predict_runtime: 17.5, nested: { a: 1 } }));
    runs.write("pred", "all_results.json", JSON.stringify({ "predict_bleu-4": 41.2 }));
    const rows = Array.from({ length: 30 }, (_, i) => JSON.stringify({ prompt: `q${i}`, predict: `p${i}`, label: `l${i}\n` }));
    runs.write("pred", "generated_predictions.jsonl", `${rows.join("\n")}\n`);
    const results = (await runs.get("/runs/pred/results", { rows: "5" })).body;
    expect(results.metrics.map((m: { file: string }) => m.file)).toEqual(["all_results.json", "predict_results.json"]);
    expect(results.metrics[1].values).toEqual({ "predict_bleu-4": 41.2, predict_runtime: 17.5, nested: '{"a":1}' });
    expect(results.predictions).toEqual({
      file: "generated_predictions.jsonl",
      rows: [0, 1, 2, 3, 4].map((i) => ({ prompt: `q${i}`, predict: `p${i}`, label: `l${i}\n` })),
      total: 30,
    });
  });

  it("answer the end of the log as a terminal shows it, with credentials blanked", async () => {
    const runs = new Studio();
    const lines = Array.from({ length: 50 }, (_, i) => `line ${i}`);
    lines.push("Downloading: 10%\rDownloading: 60%\x1b[A\rDownloading: 100%\x1b[A");
    lines.push("using token hf_abcdefghijklmnopqrstuvwxyz123456");
    runs.write("demo", "running_log.txt", `${lines.join("\n")}\n`);
    const log = (await runs.get("/runs/demo/log", { lines: "3" })).body;
    expect(log).toMatchObject({ run: "demo", file: "running_log.txt", truncated: true });
    expect(log.lines).toEqual(["line 49", "Downloading: 100%", "using token hf_[redacted]"]);
  });
});

describe("what the handler refuses", () => {
  it("answers a method a route does not take with 405", async () => {
    const runs = new Studio();
    runs.dir("demo");
    expect(await runs.call("PUT", "/runs")).toMatchObject({ status: 405, body: { error: { code: "method_not_allowed" } } });
    expect(await runs.call("POST", "/runs/demo")).toMatchObject({ status: 405, body: { error: { code: "method_not_allowed" } } });
    expect(await runs.call("PUT", "/runs/demo/log")).toMatchObject({ status: 405 });
  });

  it("refuses a run name that would leave the runs root, and answers 404 for a run that does not exist", async () => {
    const runs = new Studio();
    fs.writeFileSync(path.join(path.dirname(runs.runsRoot), "secret.json"), "{}");
    expect((await runs.get("/runs/..%2Fsecret.json")).status).toBe(400);
    expect((await runs.get("/runs/../config")).status).toBe(400);
    expect(await runs.get("/runs/nope/curves")).toMatchObject({ status: 404, body: { error: { code: "no_such_run" } } });
  });

  it("never follows a link: a linked run is not listed, and a linked file in a run reads as missing", async () => {
    const runs = new Studio();
    const outside = tempDir("lf-outside-");
    fs.writeFileSync(path.join(outside, "config.yaml"), "model_name_or_path: stolen\n");
    fs.writeFileSync(path.join(outside, "trainer_log.jsonl"), `${logLine(1, 1, { loss: 1 })}\n`);
    fs.symlinkSync(outside, path.join(runs.runsRoot, "linked"));
    runs.dir("real");
    fs.symlinkSync(path.join(outside, "config.yaml"), path.join(runs.runsRoot, "real", "config.yaml"));
    fs.symlinkSync(path.join(outside, "trainer_log.jsonl"), path.join(runs.runsRoot, "real", "trainer_log.jsonl"));

    expect((await runs.get("/runs")).body.runs.map((r: { name: string }) => r.name)).toEqual(["real"]);
    expect((await runs.get("/runs/linked")).status).toBe(404);
    expect((await runs.get("/runs/real/config")).body).toMatchObject({ file: null, text: null });
    expect((await runs.get("/runs/real/curves")).body.points).toEqual([]);
    expect((await runs.get("/runs/real")).body.run).toMatchObject({ model: null, files: { config: false, trainerLog: false } });
  });

  it("refuses a hard link, which could name a file from outside the runs root", async () => {
    const runs = new Studio();
    const outside = tempDir("lf-outside-");
    fs.writeFileSync(path.join(outside, "secret.txt"), "api_key: do-not-show-this-value-123456\n");
    runs.dir("demo");
    fs.linkSync(path.join(outside, "secret.txt"), path.join(runs.runsRoot, "demo", "running_log.txt"));
    fs.linkSync(path.join(outside, "secret.txt"), path.join(runs.runsRoot, "demo", "config.yaml"));
    expect((await runs.get("/runs/demo/log")).body).toMatchObject({ file: null, lines: [] });
    expect((await runs.get("/runs/demo/config")).body).toMatchObject({ file: null, text: null });
  });

  it("refuses a runs root that was replaced by a link", async () => {
    const base = tempDir();
    const elsewhere = tempDir("lf-elsewhere-");
    fs.mkdirSync(path.join(elsewhere, "run1"));
    fs.symlinkSync(elsewhere, path.join(base, "runs"));
    const runs = new Studio({ dataDir: base });
    expect(await runs.get("/runs")).toMatchObject({ status: 409, body: { error: { code: "runs_root_unusable" } } });
  });

  it("caps what it reads: an oversized YAML is cut, and an oversized results file is left out", async () => {
    const runs = new Studio();
    runs.write("big", "config.yaml", `stage: sft\n# ${"x".repeat(400 * 1024)}\n`);
    runs.write("big", "all_results.json", JSON.stringify({ pad: "y".repeat(2 * 1024 * 1024) }));
    const config = (await runs.get("/runs/big/config")).body;
    expect(config.truncated).toBe(true);
    expect(config.text.length).toBe(256 * 1024);
    expect((await runs.get("/runs/big/results")).body.metrics).toEqual([]);
    expect((await runs.get("/runs/big")).body.run.stage).toBe("sft");
  });

  it("writes nothing into a run while it reads it", async () => {
    const runs = new Studio();
    runs.write("demo", "config.yaml", CONFIG);
    runs.write("demo", "trainer_log.jsonl", `${logLine(1, 2, { loss: 1 })}\n`);
    const before = fs.readdirSync(path.join(runs.runsRoot, "demo")).sort();
    for (const route of ["/runs", "/runs/demo", "/runs/demo/curves", "/runs/demo/config", "/runs/demo/results", "/runs/demo/log"]) await runs.get(route);
    expect(fs.readdirSync(path.join(runs.runsRoot, "demo")).sort()).toEqual(before);
    expect(fs.readdirSync(runs.runsRoot)).toEqual(["demo"]);
  });
});
