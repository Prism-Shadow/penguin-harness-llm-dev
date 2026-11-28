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
    expect(yaml).toContain("learning_rate: 1.0e-4");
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

  it("joins a prediction's output back to the question ids", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1" })).body.job;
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
    const rows = fs.readFileSync(path.join(run.dir, "predictions", "full-1.jsonl"), "utf8").trim().split("\n").map((r) => JSON.parse(r));
    expect(rows.map((r) => [r.id, r.score])).toEqual([
      [IDS.val[0], 0.67],
      [IDS.val[1], 0.33],
      [IDS.test[0], 0],
      [IDS.test[1], 1],
      [IDS.test[2], 1],
    ]);
    expect((await l.call("GET", `/runs/${run.id}/predictions/full-1`)).body).toMatchObject({ rows: 5, unparsed: 1 });
  });

  it("fails a prediction whose output does not line up with the split", async () => {
    const l = lab();
    const run = await bundled(l);
    const ckpt = path.join(run.dir, "checkpoints", "full-1");
    fs.mkdirSync(ckpt, { recursive: true });
    fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
    const job = (await l.call("POST", `/runs/${run.id}/steps/predict`, { checkpoint: "full-1" })).body.job;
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
