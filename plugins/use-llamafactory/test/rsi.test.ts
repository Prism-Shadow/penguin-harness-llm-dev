/**
 * 「RSI 自进化」: two rounds of a finished run's learning rate.
 *
 * Given a finished baseline run with an eval loss curve (the fake machine's container, the
 * trainer log written as LlamaFactory writes it) and the workbench's Agent (the fake host),
 * when the user starts an RSI and the Agent asks for its rounds through the helper's routes,
 * then the handler opens a Session told to run two serial rounds of the learning rate only,
 * starts each round itself from the baseline's config with nothing but learning_rate changed,
 * refuses a third round, a round while the last still trains, a learning rate already tried and
 * anything after the user's Stop, and reads every number it shows from the runs' own files.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FORM_YAML, logLine, Studio } from "./helpers.js";

/** The baseline: a LoRA run (rank 16, alpha 32, dropout 0.05) at LoRA's usual 1e-4, with an eval split. */
const EVAL_YAML = FORM_YAML.replace("max_steps: 30", "max_steps: 30\nval_size: 0.1\neval_strategy: steps\neval_steps: 10").replace("lora_rank: 16", "lora_rank: 16\nlora_alpha: 32\nlora_dropout: 0.05\nlora_target: all");

const containerOf = (st: Studio, run: string) => st.machine.containerOf(path.join(st.runsRoot, run))!;

/** Writes a run's trainer log: the training loss going down, and an eval loss every 10 steps. */
function trainerLog(st: Studio, run: string, evals: [number, number][]) {
  const rows: string[] = [];
  for (let step = 1; step <= 30; step++) rows.push(logLine(step, 30, { loss: 1.5 - step * 0.03, lr: 1e-4, epoch: step / 30 }));
  for (const [step, value] of evals) rows.push(logLine(step, 30, { eval_loss: value, epoch: step / 30 }));
  st.write(run, "trainer_log.jsonl", `${rows.join("\n")}\n`);
}

/** A baseline that ran to the end, with its eval loss still falling at its last point. */
async function finishedBaseline(st: Studio, name = "router-base-1") {
  expect((await st.launch(name, [0], EVAL_YAML)).status).toBe(201);
  trainerLog(st, name, [
    [10, 0.9],
    [20, 0.8],
    [30, 0.74],
  ]);
  st.machine.finish(containerOf(st, name).name, 0);
}

async function startRsi(st: Studio, run = "router-base-1") {
  const res = await st.post("/assists", { kind: "rsi", run, lang: "zh", model: { provider: "deepseek", modelId: "deepseek-flash" } });
  expect(res.status).toBe(201);
  return res.body.assist as { id: string; sessionId: string };
}

const configWithout = (text: string, key: string) =>
  text
    .split("\n")
    .filter((l) => !l.startsWith(`${key}:`) && !l.startsWith("output_dir:"))
    .join("\n");

describe("starting an RSI", () => {
  it("opens a Session told the baseline's curves, its two serial rounds of the learning rate, and the helper calls that run them", async () => {
    const st = await new Studio().ready();
    await finishedBaseline(st);
    const assist = await startRsi(st);
    const session = st.host.session(assist.sessionId);
    expect(session.approvalMode).toBe("allow-all");
    const prompt = session.prompts[0]!;
    expect(prompt).toContain("「RSI 自进化」");
    expect(prompt).toContain(`rsi round ${assist.id} --lr`);
    expect(prompt).toContain(`rsi finish ${assist.id} --best`);
    expect(prompt).toContain("watch <run> 30");
    // The baseline as its files say: its learning rate and every eval point, the best among them.
    expect(prompt).toContain("learning_rate 1.0e-4");
    // The LoRA settings that bear on the rate are in the config lines it reads.
    for (const line of ["finetuning_type: lora", "lora_rank: 16", "lora_alpha: 32", "lora_dropout: 0.05", "lora_target: all"]) expect(prompt).toContain(line);
    expect(prompt).toContain("10: 0.9, 20: 0.8, 30: 0.74; best 0.74 at step 30");
    expect(prompt).toContain("never change another parameter");
    expect(prompt).toContain("Never run destructive commands");
    expect(prompt).toContain("Simplified Chinese");

    const detail = (await st.get(`/assists/${assist.id}`)).body;
    expect(detail.assist).toMatchObject({ kind: "rsi", run: "router-base-1", status: "running" });
    expect(detail.rsi).toMatchObject({ stopped: false, maxRounds: 2, best: "router-base-1", conclusion: null });
    expect(detail.rsi.entries).toEqual([expect.objectContaining({ round: 0, run: "router-base-1", lr: 1e-4, status: "done", bestEvalLoss: 0.74, bestEvalStep: 30 })]);
  });

  it("starts only from a finished run with an eval loss, and one RSI at a time", async () => {
    const st = await new Studio().ready();
    expect((await st.launch("still-running", [0], EVAL_YAML)).status).toBe(201);
    expect((await st.post("/assists", { kind: "rsi", run: "still-running", lang: "en" })).body.error.code).toBe("rsi_needs_done");
    st.machine.finish(containerOf(st, "still-running").name, 0);
    trainerLog(st, "still-running", [[10, 0.5]]);

    expect((await st.launch("no-eval", [1])).status).toBe(201);
    trainerLog(st, "no-eval", []);
    st.machine.finish(containerOf(st, "no-eval").name, 0);
    expect((await st.post("/assists", { kind: "rsi", run: "no-eval", lang: "en" })).body.error.code).toBe("rsi_needs_eval");

    await finishedBaseline(st, "base-a");
    await startRsi(st, "base-a");
    const second = await st.post("/assists", { kind: "rsi", run: "still-running", lang: "en" });
    expect(second.status).toBe(409);
    expect(second.body.error.code).toBe("rsi_running");
  });
});

describe("the rounds", () => {
  it("starts each round from the baseline's config with only the learning rate changed, one after the other, at most two", async () => {
    const st = await new Studio().ready();
    await finishedBaseline(st);
    const { id } = await startRsi(st);

    const r1 = await st.post(`/assists/${id}/rsi/round`, { lr: 2e-4, why: "基线的验证损失到最后仍在下降，1e-4 对 LoRA 偏保守，试 2e-4。" });
    expect(r1.status).toBe(201);
    expect(r1.body).toMatchObject({ round: 1, run: "router-rsi-1", lr: 2e-4, gpus: [0] });
    expect(await st.run("router-rsi-1")).toMatchObject({ status: "running", launch: { origin: "workbench" } });
    const base = st.read("router-base-1", "config.yaml");
    const round1 = st.read("router-rsi-1", "config.yaml");
    // YAML 1.1 reads `2e-4` as a string: the rate is written as a float LlamaFactory parses.
    expect(round1).toContain("learning_rate: 2.0e-4");
    expect(configWithout(round1, "learning_rate")).toBe(configWithout(base, "learning_rate"));

    // Round 2 waits for round 1's result.
    const early = await st.post(`/assists/${id}/rsi/round`, { lr: 1.5e-4, why: "too early" });
    expect(early.status).toBe(409);
    expect(early.body.error.code).toBe("rsi_round_running");

    trainerLog(st, "router-rsi-1", [
      [10, 0.7],
      [20, 0.62],
      [30, 0.66],
    ]);
    st.machine.finish(containerOf(st, "router-rsi-1").name, 0);

    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 1e-4, why: "back to the baseline" })).body.error.code).toBe("lr_tried");
    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 0.5, why: "huge" })).body.error.code).toBe("bad_lr");
    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 3e-4, why: "  " })).body.error.code).toBe("bad_why");

    const r2 = await st.post(`/assists/${id}/rsi/round`, { lr: "1.5e-4", why: "第 1 轮更好但在第 20 步后回升，取中间值 1.5e-4。" });
    expect(r2.status).toBe(201);
    expect(r2.body).toMatchObject({ round: 2, run: "router-rsi-2" });
    expect(st.read("router-rsi-2", "config.yaml")).toContain("learning_rate: 1.5e-4");
    trainerLog(st, "router-rsi-2", [
      [10, 0.72],
      [20, 0.64],
      [30, 0.63],
    ]);
    st.machine.finish(containerOf(st, "router-rsi-2").name, 0);

    const third = await st.post(`/assists/${id}/rsi/round`, { lr: 4e-4, why: "one more" });
    expect(third.status).toBe(409);
    expect(third.body.error.code).toBe("rsi_rounds_used");

    // Every number read from the runs: the best is the lowest best eval loss among the finished runs.
    const view = (await st.get(`/assists/${id}/rsi`)).body;
    expect(view.entries.map((e: { run: string; lr: number; bestEvalLoss: number; bestEvalStep: number }) => [e.run, e.lr, e.bestEvalLoss, e.bestEvalStep])).toEqual([
      ["router-base-1", 1e-4, 0.74, 30],
      ["router-rsi-1", 2e-4, 0.62, 20],
      ["router-rsi-2", 1.5e-4, 0.63, 30],
    ]);
    expect(view.entries[1]).toMatchObject({ why: "基线的验证损失到最后仍在下降，1e-4 对 LoRA 偏保守，试 2e-4。", evalLoss: [[10, 0.7], [20, 0.62], [30, 0.66]] });
    expect(view.best).toBe("router-rsi-1");

    expect((await st.post(`/assists/${id}/rsi/finish`, { best: "someone-else", summary: "x" })).body.error.code).toBe("bad_best");
    const done = await st.post(`/assists/${id}/rsi/finish`, { best: "router-rsi-1", summary: "基线 0.74 → 第 1 轮 0.62 → 第 2 轮 0.63，学习率 2e-4 最好。" });
    expect(done.status).toBe(200);
    st.host.complete(st.assists.list({ kind: "rsi" })[0]!.sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect((await st.get(`/assists/${id}`)).body).toMatchObject({
      assist: { status: "completed" },
      rsi: { conclusion: { best: "router-rsi-1", summary: "基线 0.74 → 第 1 轮 0.62 → 第 2 轮 0.63，学习率 2e-4 最好。" } },
    });
    // Once the Session ended, no round starts: the RSI is over.
    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 4e-4, why: "late" })).body.error.code).toBe("rsi_not_running");
  });

  it("stops at the user's Stop: the round still training stops, and no round starts after it", async () => {
    const st = await new Studio().ready();
    await finishedBaseline(st);
    const { id, sessionId } = await startRsi(st);
    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 2e-4, why: "the eval loss was still falling" })).status).toBe(201);

    const stop = await st.post(`/assists/${id}/rsi/stop`);
    expect(stop.body).toEqual({ stopped: true, sessionId });
    expect(await st.run("router-rsi-1")).toMatchObject({ status: "stopped" });
    const after = await st.post(`/assists/${id}/rsi/round`, { lr: 1.5e-4, why: "next" });
    expect(after.status).toBe(409);
    expect(after.body.error.code).toBe("rsi_not_running");
    expect((await st.get(`/assists/${id}/rsi`)).body).toMatchObject({ stopped: true });
  });

  it("names a later RSI's rounds with the next free numbers", async () => {
    const st = await new Studio().ready();
    await finishedBaseline(st);
    fs.mkdirSync(path.join(st.runsRoot, "router-rsi-1"));
    fs.mkdirSync(path.join(st.runsRoot, "router-rsi-2"));
    const { id } = await startRsi(st);
    expect((await st.post(`/assists/${id}/rsi/round`, { lr: 2e-4, why: "the eval loss was still falling" })).body.run).toBe("router-rsi-3");
  });
});

describe("the RSI a run's page shows", () => {
  /** The lookup the RSI section of a task page makes (ui/rsi-view.tsx). */
  const rsiOf = async (st: Studio, run: string) => (await st.get("/assists", { run, kind: "rsi" })).body.assists.map((a: { id: string }) => a.id);

  /** An RSI from router-base-1 that has ended; the baseline's config is stamped a minute old, so a run made again later has another. */
  async function endedRsi(st: Studio): Promise<string> {
    await finishedBaseline(st);
    st.age("router-base-1", "config.yaml", 60_000);
    const { id, sessionId } = await startRsi(st);
    st.host.complete(sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(await rsiOf(st, "router-base-1")).toEqual([id]);
    return id;
  }

  it("is not another work folder's RSI of a run with the same name, and still shows on its own run back in its folder", async () => {
    const st = await new Studio().ready();
    const id = await endedRsi(st);

    const other = path.join(st.home, "llamafactory-zh");
    expect((await st.put("/settings", { path: other })).status).toBe(200);
    expect((await st.launch("router-base-1", [0], EVAL_YAML)).status).toBe(201);
    expect(await st.run("router-base-1")).toMatchObject({ status: "running" });
    expect(await rsiOf(st, "router-base-1")).toEqual([]);

    st.machine.finish(st.machine.containerOf(path.join(other, "runs", "router-base-1"))!.name, 0);
    expect((await st.put("/settings", { path: null })).status).toBe(200);
    expect(await rsiOf(st, "router-base-1")).toEqual([id]);
  });

  it("is not the RSI of a run deleted and made again under its name", async () => {
    const st = await new Studio().ready();
    await endedRsi(st);

    expect((await st.call("DELETE", "/runs/router-base-1")).status).toBe(200);
    expect((await st.launch("router-base-1", [0], EVAL_YAML)).status).toBe(201);
    expect(await rsiOf(st, "router-base-1")).toEqual([]);
  });

  it("is never an RSI saved without its work folder", async () => {
    const st = await new Studio().ready();
    const id = await endedRsi(st);
    const state = st.host.state as { assists: Record<string, Record<string, unknown>> };
    delete state.assists[id]!.root;
    delete state.assists[id]!.runCreatedAt;
    expect(await rsiOf(st, "router-base-1")).toEqual([]);
  });
});
