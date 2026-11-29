/**
 * The job runner, through the API the page and the Agent use.
 *
 * - A pipeline step runs as a detached process: its JSON-lines events become the job's progress
 *   and spend, and its final `done` the job's result; the key reaches it only as a file path.
 * - Jobs outlive the handler: a reload re-attaches to a process still running and settles one
 *   that finished meanwhile; one that vanished without an exit code is `lost`.
 * - Abort stops the process group or the container and the job stays aborted.
 * - A GPU job is a named container on its GPU, as the server's own user, with no secret in its
 *   command line; a second job on the same GPU is refused until the first ends.
 * - A failed container says why (CUDA out of memory, the OOM killer), and a prediction job's
 *   output is joined back to the question ids or the job fails.
 * - A prediction scores by expected value over the labels with the scorer in the image; greedy
 *   generation is a separate readout kept for comparison.
 * - A training run with a validation split keeps every half-epoch checkpoint, then the one with
 *   the best validation AUC.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { IDS, lab, settle } from "./helpers.js";

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function newRun(l: ReturnType<typeof lab>, id = "r1") {
  const res = await l.call("POST", "/runs", { from: "new", id });
  expect(res.status).toBe(201);
  return res.body.run;
}

describe("the test harness", () => {
  it("never reaches the machine's Docker: a docker on PATH refuses to run", async () => {
    const { nodeExec } = await import("../workbenches/router_lab/lib/exec.js");
    const res = await nodeExec.run("docker", ["image", "ls"]);
    expect(res.code).toBe(97);
    expect(res.stderr).toContain("must not run the real docker");
  });

  it("gives the handler a Docker that is a fake, and detached jobs a docker that is a fake", async () => {
    const l = lab();
    expect(await l.ctx.exec.run("docker", ["version", "--format", "{{.Server.Version}}"])).toMatchObject({ code: 0, stdout: "29.0.0\n" });
    expect(l.ctx.env(l.ctx.defaults).docker).not.toBe("docker");
  });
});

describe("a pipeline step", () => {
  it("runs detached and reports the pipeline's progress, spend and final summary", async () => {
    const l = lab();
    await l.setUv(`
echo '{"event":"progress","command":"answer","stage":"answer","done":1,"total":4,"spend_cny":0.25,"budget_cny":100}'
echo 'calling hy4-flash' >&2
echo '{"event":"done","command":"answer","answered":4,"spend_cny":1.5}'
`);
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "not-a-real-key", { mode: 0o600 });
    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } } });
    const run = await newRun(l);
    fs.writeFileSync(path.join(run.dir, "candidates.jsonl"), '{"id":"a"}\n');

    const started = await l.call("POST", "/runs/r1/steps/answer", { mode: "pilot" });
    expect(started.status).toBe(202);
    const job = await settle(l, started.body.job.id);

    expect(job.status).toBe("succeeded");
    expect(job.result).toMatchObject({ event: "done", answered: 4 });
    expect(job.spentCny).toBe(1.5);
    const argv = fs.readFileSync(path.join(l.root, "argv.log"), "utf8");
    expect(argv).toContain(
      `router-lab answer --run ${run.dir} --key-file tokendance=${keyFile} --base-url tokendance=https://tokendance.space/gateway/v1 --budget-cny 100 --concurrency 16 --plan tokendance/hy4-flash@none:3,tokendance/hy4:1`,
    );
    expect(argv).toContain("--limit 150");
    expect(argv).not.toContain("not-a-real-key");
    const log = await l.call("GET", `/jobs/${job.id}/logs`, null, { cursor: "0" });
    expect(log.body.text).toContain("calling hy4-flash");
  });

  it("fails with the pipeline's own message, and a budget stop says how to go on", async () => {
    const l = lab();
    await l.setUv(`echo '{"event":"error","command":"answer","message":"budget","spend_cny":99.9}'; exit 1`);
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "k", { mode: 0o600 });
    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } } });
    const run = await newRun(l);
    fs.writeFileSync(path.join(run.dir, "candidates.jsonl"), '{"id":"a"}\n');

    const job = await settle(l, (await l.call("POST", "/runs/r1/steps/answer", { mode: "full" })).body.job.id);

    expect(job.status).toBe("failed");
    expect(job.exitCode).toBe(1);
    expect(job.error).toMatchObject({ code: "budget", message: "budget" });
    expect(job.error.next).toMatch(/budget/i);
  });

  it("is refused before it starts when its input is missing", async () => {
    const l = lab();
    await l.setUv("exit 0");
    await newRun(l);
    const res = await l.call("POST", "/runs/r1/steps/label", {});
    expect(res.status).toBe(409);
    expect(res.body.error).toMatchObject({ code: "missing_answers" });
    expect(res.body.error.next).toContain("/runs/r1/steps/answer");
  });
});

describe("a job across reloads", () => {
  it("re-attaches to a process still running and settles it once it exits", async () => {
    const l = lab();
    const gate = path.join(l.root, "gate");
    await l.setUv(`while [ ! -f '${gate}' ]; do sleep 0.05; done; echo '{"event":"done","command":"collect","candidates":10}'`);
    await newRun(l);
    const id = (await l.call("POST", "/runs/r1/steps/collect", { size: 10 })).body.job.id;

    const reloaded = l.reload();
    expect((await reloaded.call("GET", `/jobs/${id}`)).body.job.status).toBe("running");
    fs.writeFileSync(gate, "");
    const job = await settle(reloaded, id);

    expect(job.status).toBe("succeeded");
    expect(job.result).toMatchObject({ candidates: 10 });
  });

  it("marks a process that vanished without an exit code as lost", async () => {
    const l = lab();
    await l.setUv("sleep 30");
    await newRun(l);
    const id = (await l.call("POST", "/runs/r1/steps/collect", {})).body.job.id;
    const pid = (l.state() as { jobs: { id: string; pid: number }[] }).jobs.find((j) => j.id === id)!.pid;
    process.kill(-pid, "SIGKILL");
    await sleep(100);

    const job = await settle(l.reload(), id);
    expect(job.status).toBe("lost");
    expect(job.error.code).toBe("job_lost");
  });

  it("aborts a running process and keeps it aborted", async () => {
    const l = lab();
    await l.setUv("sleep 30");
    await newRun(l);
    const id = (await l.call("POST", "/runs/r1/steps/collect", {})).body.job.id;

    const aborted = await l.call("POST", `/jobs/${id}/abort`);
    expect(aborted.body.job.status).toBe("aborted");
    await sleep(200);
    expect((await l.reload().call("GET", `/jobs/${id}`)).body.job.status).toBe("aborted");
    const pid = (l.state() as { jobs: { id: string; pid: number }[] }).jobs.find((j) => j.id === id)!.pid;
    expect(() => process.kill(pid, 0)).toThrow();
  });

  it("refuses a second job of the same kind on the same run", async () => {
    const l = lab();
    await l.setUv("sleep 30");
    await newRun(l);
    const first = (await l.call("POST", "/runs/r1/steps/collect", {})).body.job.id;
    const second = await l.call("POST", "/runs/r1/steps/collect", {});
    expect(second.status).toBe(409);
    expect(second.body.error.code).toBe("job_running");
    await l.call("POST", `/jobs/${first}/abort`);
  });
});

describe("a GPU job", () => {
  async function bundled(l: ReturnType<typeof lab>) {
    await l.call("PUT", "/settings", { packageDir: l.packageDir, baseModelPath: l.root });
    const res = await l.call("POST", "/runs", { from: "bundled" });
    expect(res.status).toBe(201);
    return res.body.run;
  }

  it("is a named container on the train GPU, as this user, with no secret in it", async () => {
    const l = lab();
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "sk-secret-value-123456", { mode: 0o600 });
    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } }, trainGpu: 0 });
    const run = await bundled(l);

    const res = await l.call("POST", `/runs/${run.id}/steps/train`, { method: "lora", epochs: 2 });
    expect(res.status).toBe(202);
    const job = res.body.job;
    const c = l.docker.only(`router-lab-train-${run.id}-${job.id}`);

    expect(c.argv).toEqual(expect.arrayContaining(["--gpus", "device=0", "--user", "1234:1234", "--ipc=host", "USER=lf", "LOGNAME=lf"]));
    expect(c.argv).toContain("llamafactory:router-lab");
    expect(c.argv).toContain(`${l.root}:/models/base:ro`);
    expect(c.argv).toContain(`${run.dir}:/work/run`);
    expect(c.argv.join(" ")).not.toContain("sk-secret");
    expect(c.argv.join(" ")).not.toContain(keyFile);
    const yaml = fs.readFileSync(path.join(c.jobDir, "train.yaml"), "utf8");
    expect(yaml).toContain("finetuning_type: lora");
    expect(yaml).toContain("freeze_vision_tower: true");
    expect(yaml).toContain("template: qwen3_5");
    expect(yaml).toContain("enable_thinking: false");
    expect(yaml).toContain("learning_rate: 5.0e-5");
    expect(yaml).toContain(`output_dir: /work/run/checkpoints/${job.args.name}`);
  });

  it("holds its GPU until it ends: a second GPU job waits", async () => {
    const l = lab();
    const run = await bundled(l);
    const train = (await l.call("POST", `/runs/${run.id}/steps/train`, {})).body.job;
    const ckpt = path.join(run.dir, "checkpoints", "done-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");

    const busy = await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "done-1" });
    expect(busy.status).toBe(409);
    expect(busy.body.error).toMatchObject({ code: "gpu_busy" });
    expect(busy.body.error.next).toContain(train.id);

    l.docker.finish(l.docker.only("router-lab-train").name, 0, '{"current_steps": 5, "total_steps": 10, "loss": 0.4}\n');
    expect((await l.call("GET", `/jobs/${train.id}`)).body.job.status).toBe("succeeded");
    expect(l.docker.containers.size).toBe(0);
    expect((await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "done-1" })).status).toBe(202);
  });

  it("keeps every half-epoch checkpoint, then the one with the best validation AUC", async () => {
    const l = lab();
    const run = await bundled(l);
    const rows = Array.from({ length: 100 }, (_, i) => ({ id: `t${i}`, instruction: "Rate…", input: `q${i}`, output: "0.00" }));
    fs.writeFileSync(path.join(run.dir, "llamafactory", "router_train.json"), JSON.stringify(rows));
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, { method: "full", target: "strings" })).body.job;
    const c = l.docker.only("router-lab-train");
    const yaml = fs.readFileSync(path.join(c.jobDir, "train.yaml"), "utf8");
    // 100 rows at an effective batch of 16 is 7 steps an epoch: evaluated and saved every 4, all 6 kept over 3 epochs.
    for (const line of ["eval_dataset: router_val", "eval_strategy: steps", "eval_steps: 4", "save_strategy: steps", "save_steps: 4", "save_total_limit: 6"])
      expect(yaml).toMatch(new RegExp(`^${line}$`, "m"));
    expect(yaml).not.toContain("load_best_model_at_end");
    // After training, the scorer picks the checkpoint by validation AUC in the same container.
    expect(c.argv.join(" ")).toContain("llamafactory-cli train /work/job/train.yaml && python /work/job/score.py select --config /work/job/select.json");
    expect(JSON.parse(fs.readFileSync(path.join(c.jobDir, "select.json"), "utf8"))).toMatchObject({
      model: { model_name_or_path: `/work/run/checkpoints/${job.args.name}`, finetuning_type: "full" },
      output_dir: `/work/run/checkpoints/${job.args.name}`,
      val: "/work/run/llamafactory/router_val.json",
      outcomes: "/work/run/outcomes_val.jsonl",
    });

    // Until the selection has run there is no kept checkpoint; then its comparison and the kept one.
    const ckptDir = path.join(run.dir, "checkpoints", job.args.name);
    fs.mkdirSync(ckptDir, { recursive: true });
    fs.writeFileSync(path.join(ckptDir, "trainer_log.jsonl"), [{ current_steps: 4, total_steps: 21, loss: 0.9 }, { current_steps: 4, total_steps: 21, eval_loss: 0.31 }].map((r) => JSON.stringify(r)).join("\n") + "\n");
    expect((await l.call("GET", `/jobs/${job.id}/loss`)).body).toMatchObject({ best: null, checkpoints: [] });
    fs.writeFileSync(
      path.join(ckptDir, "selection.json"),
      JSON.stringify({
        metric: "val_auc",
        kept: { step: 8, val_auc: 0.71, eval_loss: 0.27 },
        checkpoints: [
          { step: 8, val_auc: 0.71, eval_loss: 0.27 },
          { step: 4, val_auc: 0.64, eval_loss: 0.31 },
        ],
      }),
    );
    const loss = (await l.call("GET", `/jobs/${job.id}/loss`)).body;
    expect(loss.best).toEqual({ step: 8, valAuc: 0.71, evalLoss: 0.27 });
    expect(loss.checkpoints.map((x: { step: number }) => x.step)).toEqual([4, 8]);
  });

  it("trains another target on rewritten copies, and scores its checkpoint over that target's labels", async () => {
    const l = lab();
    const run = await bundled(l);
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, { target: "count", name: "count-1" })).body.job;
    expect(job.args).toMatchObject({ target: "count", dataset: "router_train_count" });
    const c = l.docker.only("router-lab-train");
    const yaml = fs.readFileSync(path.join(c.jobDir, "train.yaml"), "utf8");
    expect(yaml).toMatch(/^# target: count/m);
    expect(yaml).toMatch(/^dataset: router_train_count$/m);
    expect(yaml).toMatch(/^eval_dataset: router_val_count$/m);
    const select = JSON.parse(fs.readFileSync(path.join(c.jobDir, "select.json"), "utf8"));
    expect(select).toMatchObject({ labels: ["0", "1", "2", "3"], first_token: true });

    // The checkpoint's target follows it into prediction and serving.
    l.docker.finish(c.name, 0);
    const ckpt = path.join(run.dir, "checkpoints", "count-1");
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    expect((await l.call("GET", `/jobs/${job.id}`)).body.job.status).toBe("succeeded");
    const predict = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "count-1" })).body.job;
    expect(predict.args.target).toBe("count");
    const score = JSON.parse(fs.readFileSync(path.join(l.docker.only("router-lab-predict").jobDir, "score.json"), "utf8"));
    expect(score).toMatchObject({ labels: ["0", "1", "2", "3"], values: [0, 1 / 3, 2 / 3, 1], first_token: true });
  });

  it("reads a count checkpoint's greedy answer as a third of the count", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "count-2");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    fs.writeFileSync(path.join(ckpt, "router-lab.json"), JSON.stringify({ name: "count-2", method: "full", args: { target: "count" } }));
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "count-2", mode: "generate" })).body.job;
    const c = l.docker.only("router-lab-predict");
    const write = (split: string, preds: string[]) => {
      fs.mkdirSync(path.join(c.jobDir, split), { recursive: true });
      fs.writeFileSync(path.join(c.jobDir, split, "generated_predictions.jsonl"), preds.map((p) => JSON.stringify({ predict: p })).join("\n") + "\n");
    };
    write("val", ["0", "3"]);
    write("test", ["1", "2", "0"]);
    l.docker.finish(c.name, 0);
    expect((await l.call("GET", `/jobs/${job.id}`)).body.job.status).toBe("succeeded");
    const rows = fs.readFileSync(path.join(run.dir, "predictions", "count-2.gen.jsonl"), "utf8").trim().split("\n").map((r) => JSON.parse(r));
    expect(rows.map((r) => Number(r.score.toFixed(4)))).toEqual([0, 1, 0.3333, 0.6667, 0]);
  });

  it("trains the sweep's best configuration when asked for nothing", async () => {
    const l = lab();
    const run = await bundled(l);
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, {})).body.job;
    expect(job.args).toMatchObject({ name: "lora-1", method: "lora", loraRank: 64, loraAlpha: 128, learningRate: 5e-5, epochs: 5, target: "binary", binaryCut: 1, balance: "none" });
    const yaml = fs.readFileSync(path.join(l.docker.only("router-lab-train").jobDir, "train.yaml"), "utf8");
    for (const line of ["finetuning_type: lora", "lora_rank: 64", "lora_alpha: 128", "learning_rate: 5.0e-5", "num_train_epochs: 5", "dataset: router_train_binary1"])
      expect(yaml).toMatch(new RegExp(`^${line}$`, "m"));
  });

  it("selects LoRA checkpoints on their base model", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.call("POST", `/runs/${run.id}/steps/train`, { method: "lora", name: "lora-a" });
    const config = JSON.parse(fs.readFileSync(path.join(l.docker.only("router-lab-train").jobDir, "select.json"), "utf8"));
    expect(config.model).toEqual({ model_name_or_path: "/models/base", adapter_name_or_path: "/work/run/checkpoints/lora-a", finetuning_type: "lora" });
  });

  it("keeps the last checkpoint of a run trained without validation", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.call("POST", `/runs/${run.id}/steps/train`, { evalOnVal: false });
    const yaml = fs.readFileSync(path.join(l.docker.only("router-lab-train").jobDir, "train.yaml"), "utf8");
    expect(yaml).toMatch(/^save_strategy: epoch$/m);
    expect(yaml).not.toContain("eval_dataset");
    expect(l.docker.only("router-lab-train").argv.join(" ")).not.toContain("score.py select");
  });

  it("says a CUDA out-of-memory failure is one, with what to change", async () => {
    const l = lab();
    const run = await bundled(l);
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, { batchSize: 64 })).body.job;
    l.docker.finish(l.docker.only("router-lab-train").name, 1, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n");

    const settled = (await l.call("GET", `/jobs/${job.id}`)).body.job;
    expect(settled.status).toBe("failed");
    expect(settled.error.code).toBe("cuda_oom");
    expect(settled.error.next).toMatch(/batch size/i);
  });

  it("is lost when its container disappears without an exit code", async () => {
    const l = lab();
    const run = await bundled(l);
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, {})).body.job;
    l.docker.containers.clear();
    expect((await l.call("GET", `/jobs/${job.id}`)).body.job.status).toBe("lost");
  });

  it("scores by expected value with the scorer in the image, and joins the scores to the question ids", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1" })).body.job;
    expect(job.args).toMatchObject({ checkpoint: "full-1", mode: "expected" });
    const c = l.docker.only("router-lab-predict");
    expect(c.argv.join(" ")).toContain("python /work/job/score.py predict --config /work/job/score.json");
    expect(fs.readFileSync(path.join(c.jobDir, "score.py"), "utf8")).toBe("# the router's scorer\n");
    const config = JSON.parse(fs.readFileSync(path.join(c.jobDir, "score.json"), "utf8"));
    expect(config).toMatchObject({
      model: { model_name_or_path: "/work/run/checkpoints/full-1", finetuning_type: "full" },
      template: "qwen3_5",
      labels: ["0.00", "0.33", "0.67", "1.00"],
      predict: [
        { in: "/work/run/llamafactory/router_val.json", out: "/work/job/val/scores.jsonl" },
        { in: "/work/run/llamafactory/router_test.json", out: "/work/job/test/scores.jsonl" },
      ],
    });
    const write = (split: string, ids: string[], scores: number[]) => {
      fs.mkdirSync(path.join(c.jobDir, split), { recursive: true });
      fs.writeFileSync(
        path.join(c.jobDir, split, "scores.jsonl"),
        scores.map((score, i) => JSON.stringify({ index: i, id: ids[i], score, probs: [0.25, 0.25, 0.25, 0.25] })).join("\n") + "\n",
      );
    };
    write("val", IDS.val, [0.12, 0.81]);
    write("test", IDS.test, [0.05, 0.5, 0.97]);
    l.docker.finish(c.name, 0);

    expect((await l.call("GET", `/jobs/${job.id}`)).body.job.status).toBe("succeeded");
    const rows = fs.readFileSync(path.join(run.dir, "predictions", "full-1.jsonl"), "utf8").trim().split("\n").map((r) => JSON.parse(r));
    expect(rows.map((r) => [r.id, r.split, r.score])).toEqual([
      [IDS.val[0], "val", 0.12],
      [IDS.val[1], "val", 0.81],
      [IDS.test[0], "test", 0.05],
      [IDS.test[1], "test", 0.5],
      [IDS.test[2], "test", 0.97],
    ]);
    expect(rows[0].probs).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect((await l.call("GET", `/runs/${run.id}/predictions/full-1`)).body).toMatchObject({ readout: "expected", rows: 5 });
  });

  it("fails a prediction whose scores belong to other questions", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1" })).body.job;
    const c = l.docker.only("router-lab-predict");
    for (const [split, ids] of [["val", ["v2", "v1"]], ["test", IDS.test]] as const) {
      fs.mkdirSync(path.join(c.jobDir, split), { recursive: true });
      fs.writeFileSync(path.join(c.jobDir, split, "scores.jsonl"), ids.map((id, i) => JSON.stringify({ index: i, id, score: 0.5 })).join("\n") + "\n");
    }
    l.docker.finish(c.name, 0);
    const settled = (await l.call("GET", `/jobs/${job.id}`)).body.job;
    expect(settled.status).toBe("failed");
    expect(settled.error.message).toMatch(/belongs to v2, not v1/);
  });

  it("keeps greedy generation as a readout of its own, for comparison", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1", mode: "generate" })).body.job;
    const c = l.docker.only("router-lab-predict");
    expect(fs.readFileSync(path.join(c.jobDir, "predict-test.yaml"), "utf8")).toContain("eval_dataset: router_test");
    const write = (split: string, preds: string[]) => {
      fs.mkdirSync(path.join(c.jobDir, split), { recursive: true });
      fs.writeFileSync(path.join(c.jobDir, split, "generated_predictions.jsonl"), preds.map((p) => JSON.stringify({ prompt: "…", predict: p, label: "0.33" })).join("\n") + "\n");
    };
    write("val", ["0.67", "<think>\n\n</think>\n\n0.33"]);
    write("test", ["0", "1.00", "no idea"]);
    l.docker.finish(c.name, 0);

    expect((await l.call("GET", `/jobs/${job.id}`)).body.job.status).toBe("succeeded");
    // The greedy readout is kept apart: the expected-value predictions are not overwritten.
    expect(fs.existsSync(path.join(run.dir, "predictions", "full-1.jsonl"))).toBe(false);
    const rows = fs.readFileSync(path.join(run.dir, "predictions", "full-1.gen.jsonl"), "utf8").trim().split("\n").map((r) => JSON.parse(r));
    expect(rows.map((r) => [r.id, r.score])).toEqual([
      [IDS.val[0], 0.67],
      [IDS.val[1], 0.33],
      [IDS.test[0], 0],
      [IDS.test[1], 1],
      [IDS.test[2], 1],
    ]);
    expect((await l.call("GET", `/runs/${run.id}/predictions/full-1.gen`)).body).toMatchObject({ readout: "generate", rows: 5, unparsed: 1 });
  });

  it("fails a greedy prediction whose output does not line up with the split", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1", mode: "generate" })).body.job;
    const c = l.docker.only("router-lab-predict");
    for (const split of ["val", "test"]) {
      fs.mkdirSync(path.join(c.jobDir, split), { recursive: true });
      fs.writeFileSync(path.join(c.jobDir, split, "generated_predictions.jsonl"), '{"predict":"0.5"}\n');
    }
    l.docker.finish(c.name, 0);

    const settled = (await l.call("GET", `/jobs/${job.id}`)).body.job;
    expect(settled.status).toBe("failed");
    expect(settled.error.message).toMatch(/do not line up/);
  });

  it("aborts a container by stopping and removing it", async () => {
    const l = lab();
    const run = await bundled(l);
    const job = (await l.call("POST", `/runs/${run.id}/steps/train`, {})).body.job;
    const res = await l.call("POST", `/jobs/${job.id}/abort`);
    expect(res.body.job.status).toBe("aborted");
    expect(l.docker.containers.size).toBe(0);
    expect(l.docker.calls.some((c) => c[0] === "stop")).toBe(true);
  });
});
