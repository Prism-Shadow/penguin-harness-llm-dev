/**
 * The AI assists: the launch page's conversation, 「让 AI 看看」 and 「让 AI 准备环境」.
 *
 * Given the workbench's Agent (the fake host's Sessions),
 * when the page asks for an assist,
 * then the handler opens a Session on the model the user chose, with every tool allowed and a
 * prompt that names every path the Agent needs and forbids starting training; it settles the
 * assist from the Session's result when the turn ends — live, or on the next read, or after a
 * restart — and reads the config the Agent wrote back as the draft of a checklist.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FORM_YAML, Studio } from "./helpers.js";

const MODEL = { provider: "deepseek", modelId: "deepseek-flash" };

function writeDraft(st: Studio, id: string, yaml: string, meta: unknown) {
  fs.writeFileSync(path.join(st.draftsDir, `${id}.yaml`), yaml);
  fs.writeFileSync(path.join(st.draftsDir, `${id}.json`), JSON.stringify(meta));
}

describe("a configure turn", () => {
  it("asks the Agent on the chosen model, with every path it needs, never to train, and drafts a checklist from what it wrote", async () => {
    const st = await new Studio().ready();
    const res = await st.post("/assists", {
      kind: "configure",
      lang: "zh",
      request: "用我上传的客服对话微调 Qwen3.5-0.8B，LoRA，跑 3 个 epoch",
      yaml: FORM_YAML,
      name: "",
      gpus: [0],
      model: MODEL,
    });
    expect(res.status).toBe(201);
    const { assist } = res.body;
    expect(assist).toMatchObject({ kind: "configure", status: "running" });
    const session = st.host.session(assist.sessionId);
    expect(session).toMatchObject({ model: MODEL, approvalMode: "allow-all" });
    const prompt = session.prompts[0]!;
    expect(prompt).toContain("Do NOT start training");
    expect(prompt).toContain("用我上传的客服对话微调");
    expect(prompt).toContain(st.datasetsDir);
    expect(prompt).toContain(path.join(st.draftsDir, `${assist.id}.yaml`));
    expect(prompt).toContain("Simplified Chinese");
    expect(prompt).toContain("「确认并开始训练」");
    expect(prompt).toContain("\"summary\"");

    expect((await st.get(`/assists/${assist.id}`)).body.assist.status).toBe("running");
    writeDraft(st, assist.id, FORM_YAML.replace("max_steps: 30", "num_train_epochs: 3").concat("output_dir: /tmp/x\n"), { name: "qwen-support-lora", gpus: [1], summary: "用你上传的客服对话（64 条）做 LoRA 微调，\n跑 3 个 epoch，放在空闲的 GPU 1 上。", asked: ["num_train_epochs", "Not A Key", 3, "num_train_epochs"] });
    st.host.complete(assist.sessionId, "已按要求写好两个文件。");
    await new Promise((resolve) => setTimeout(resolve, 0));

    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got.assist).toMatchObject({ status: "completed" });
    // The page shows the summary the Agent wrote for the user, as one paragraph — not its final message.
    expect(got.summary).toBe("用你上传的客服对话（64 条）做 LoRA 微调， 跑 3 个 epoch，放在空闲的 GPU 1 上。");
    expect(got.draft).toMatchObject({ name: "qwen-support-lora", gpus: [1] });
    expect(got.draft.yaml).toContain("num_train_epochs: 3");
    expect(got.draft.yaml).not.toContain("output_dir");
    expect(got.problems).toEqual([]);
    // The keys the request set, as the Agent names them: the checklist keeps them when another row changes.
    expect(got.asked).toEqual(["num_train_epochs"]);
    expect(prompt).toContain('"asked": [');
  });

  it("says what is wrong with a draft the Agent got wrong, and drops a name already taken", async () => {
    const st = await new Studio().ready();
    await st.launch("taken", [0]);
    const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "train something" })).body;
    writeDraft(st, assist.id, FORM_YAML.replace("Qwen/Qwen3.5-0.8B", "/models/qwen"), { name: "taken", gpus: [0] });
    st.host.complete(assist.sessionId, "Done.");
    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got.draft.name).toBe("");
    expect(got.problems).toContainEqual(expect.objectContaining({ code: "model_id" }));
  });
});

describe("「让 AI 看看」", () => {
  it("points the Agent at the failed run's folder and error, and offers its fix as a checklist", async () => {
    const st = await new Studio().ready();
    await st.launch("broken", [0]);
    st.append("broken", "running_log.txt", "Traceback (most recent call last):\nValueError: Template qwen3_5x does not exist.\n");
    st.machine.finish(st.machine.containerOf(path.join(st.runsRoot, "broken"))!.name, 1);

    const { assist } = (await st.post("/assists", { kind: "diagnose", run: "broken", lang: "en" })).body;
    const prompt = st.host.session(assist.sessionId).prompts[0]!;
    expect(prompt).toContain(path.join(st.runsRoot, "broken"));
    expect(prompt).toContain("ValueError: Template qwen3_5x does not exist.");
    expect(prompt).toContain("Do NOT start training");

    // The Agent lists keys it kept from the failed run as "asked"; the fix changed only the rate.
    writeDraft(st, assist.id, FORM_YAML.replace("learning_rate: 1.0e-4", "learning_rate: 5.0e-5").replace("max_steps: 30", "max_steps: 30.0"), {
      name: "broken-2",
      gpus: [0],
      asked: ["learning_rate", "lora_rank", "template", "max_steps", "model_name_or_path"],
    });
    st.host.complete(assist.sessionId, "The template name was wrong; it is qwen3_5.");
    expect((await st.get("/assists", { run: "broken", kind: "diagnose" })).body.assists.map((a: { id: string }) => a.id)).toEqual([assist.id]);
    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got.draft).toMatchObject({ name: "broken-2", gpus: [0] });
    // A diagnosis answers no request: its checklist keeps only what the fix changed, whatever the Agent listed.
    expect(got.asked).toEqual(["learning_rate"]);
  });

  it("answers with a summary alone when the fix is not in the config", async () => {
    const st = await new Studio().ready();
    await st.launch("oom", [0]);
    st.append("oom", "running_log.txt", "torch.OutOfMemoryError: CUDA out of memory.\n");
    st.machine.finish(st.machine.containerOf(path.join(st.runsRoot, "oom"))!.name, 1);
    const { assist } = (await st.post("/assists", { kind: "diagnose", run: "oom", lang: "en" })).body;
    expect(st.host.session(assist.sessionId).prompts[0]).toContain("\u201cConfirm and start training\u201d");
    fs.writeFileSync(path.join(st.draftsDir, `${assist.id}.json`), JSON.stringify({ summary: "The GPU is shared with another job; free it and start again." }));
    st.host.complete(assist.sessionId, "Done.");
    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got).toMatchObject({ draft: null, summary: "The GPU is shared with another job; free it and start again." });
  });

  it("refuses a run that does not exist", async () => {
    const st = await new Studio().ready();
    expect((await st.post("/assists", { kind: "diagnose", run: "nope", lang: "en" })).status).toBe(404);
  });
});

describe("the diagnosis a failed run's page shows", () => {
  /** The lookup the failed run's page makes (ui/failure-view.tsx). */
  const diagnosisOf = async (st: Studio, run: string) => (await st.get("/assists", { run, kind: "diagnose" })).body.assists.map((a: { id: string }) => a.id);

  /** Fails a run named `broken` in the work folder in effect. */
  async function failed(st: Studio, root: string): Promise<void> {
    expect((await st.launch("broken", [0])).status).toBe(201);
    st.machine.finish(st.machine.containerOf(path.join(root, "broken"))!.name, 1);
  }

  /** A finished diagnosis of `broken`; its config is stamped a minute old, so a run made again later has another. */
  async function diagnosed(st: Studio): Promise<string> {
    await failed(st, st.runsRoot);
    st.age("broken", "config.yaml", 60_000);
    const { assist } = (await st.post("/assists", { kind: "diagnose", run: "broken", lang: "en" })).body;
    st.host.complete(assist.sessionId, "The template name was wrong.");
    expect(await diagnosisOf(st, "broken")).toEqual([assist.id]);
    return assist.id;
  }

  it("is not another work folder's diagnosis of a failed run with the same name, and still shows on its own run back in its folder", async () => {
    const st = await new Studio().ready();
    const id = await diagnosed(st);

    const other = path.join(st.home, "llamafactory-zh");
    expect((await st.put("/settings", { path: other })).status).toBe(200);
    await failed(st, path.join(other, "runs"));
    expect(await diagnosisOf(st, "broken")).toEqual([]);

    expect((await st.put("/settings", { path: null })).status).toBe(200);
    expect(await diagnosisOf(st, "broken")).toEqual([id]);
  });

  it("is not the diagnosis of a run deleted and made again under its name", async () => {
    const st = await new Studio().ready();
    await diagnosed(st);
    expect((await st.call("DELETE", "/runs/broken")).status).toBe(200);
    await failed(st, st.runsRoot);
    expect(await diagnosisOf(st, "broken")).toEqual([]);
  });

  it("is never one saved without its work folder, as 0.3.0 saved them; asking again diagnoses anew", async () => {
    const st = await new Studio().ready();
    const id = await diagnosed(st);
    const state = st.host.state as { assists: Record<string, Record<string, unknown>> };
    delete state.assists[id]!.root;
    delete state.assists[id]!.runCreatedAt;
    expect(await diagnosisOf(st, "broken")).toEqual([]);

    const again = (await st.post("/assists", { kind: "diagnose", run: "broken", lang: "en" })).body.assist;
    expect(await diagnosisOf(st, "broken")).toEqual([again.id]);
  });
});

describe("an assist across a restart, and a turn that fails", () => {
  it("settles from the Session's result after a restart, and keeps a failure's error", async () => {
    const st = await new Studio().ready();
    const { assist } = (await st.post("/assists", { kind: "prepare", lang: "en" })).body;
    expect(st.host.session(assist.sessionId).prompts[0]).toContain("Do NOT start any training run");
    st.boot();
    st.host.fail(assist.sessionId, "The provider refused the key.");
    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got.assist).toMatchObject({ status: "failed", error: "The provider refused the key." });
    expect(got.draft).toBeNull();
  });
});

describe("the launch page's conversation", () => {
  const routerRows = [
    { instruction: "Is this question hard for a small model?", input: "What is 2 + 2?", output: "easy" },
    { instruction: "Is this question hard for a small model?", input: "Prove that there are infinitely many primes.", output: "hard" },
  ];

  it("lets the Agent bring the data in: it writes the file into the datasets folder, registers it, and the draft trains on it", async () => {
    const st = await new Studio().ready();
    const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "Fetch the Router Lab training data and train a LoRA router on it", yaml: FORM_YAML, gpus: [0] })).body;
    const prompt = st.host.session(assist.sessionId).prompts[0]!;
    expect(prompt).toContain(`directly in ${st.datasetsDir}`);
    expect(prompt).toContain("lf.mjs register <file name>");

    // What the Agent does with its tools: the file, then the helper's register call, then the draft.
    fs.writeFileSync(path.join(st.datasetsDir, "router_train.jsonl"), routerRows.map((r) => JSON.stringify(r)).join("\n"));
    expect((await st.post("/datasets/register", { file: "router_train.jsonl" })).status).toBe(201);
    const yaml = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: router_train");
    writeDraft(st, assist.id, yaml, { name: "router-lora", gpus: [0], summary: "Fetched the Router Lab training data (2 rows) and set up a LoRA run on GPU 0." });
    st.host.complete(assist.sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));

    const got = (await st.get(`/assists/${assist.id}`)).body;
    expect(got.problems).toEqual([]);
    expect(got.draft.yaml).toContain("dataset: router_train");
    expect((await st.get("/datasets")).body.user).toEqual([expect.objectContaining({ name: "router_train", file: "router_train.jsonl", rows: 2 })]);
    expect((await st.launch("router-lora", [0], got.draft.yaml)).status).toBe(201);
  });

  it("continues in the same Session when the user follows up, and reads back every turn with what the Agent said", async () => {
    const st = await new Studio().ready();
    const first = (await st.post("/assists", { kind: "configure", lang: "en", request: "Train Qwen3.5-0.8B on alpaca", yaml: FORM_YAML, model: MODEL })).body.assist;
    writeDraft(st, first.id, FORM_YAML, { name: "alpaca-lora", gpus: [0], summary: "LoRA on the alpaca demo, 30 steps on GPU 0." });
    st.host.complete(first.sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));

    const res = await st.post("/assists", { kind: "configure", lang: "en", request: "Make it 3 epochs instead", yaml: FORM_YAML, follow: first.id });
    expect(res.status).toBe(201);
    const second = res.body.assist;
    expect(second).toMatchObject({ sessionId: first.sessionId, thread: first.id, request: "Make it 3 epochs instead", status: "running" });
    const session = st.host.session(first.sessionId);
    expect(session.prompts).toHaveLength(2);
    expect(session.prompts[1]).toContain("Make it 3 epochs instead");
    expect(session.prompts[1]).toContain(path.join(st.draftsDir, `${second.id}.yaml`));

    // While the Agent answers, a second follow-up waits.
    expect((await st.post("/assists", { kind: "configure", lang: "en", request: "and 2 GPUs", follow: second.id })).status).toBe(409);

    writeDraft(st, second.id, FORM_YAML.replace("max_steps: 30", "num_train_epochs: 3"), { name: "alpaca-lora-3ep", gpus: [0], summary: "Now 3 epochs instead of 30 steps." });
    st.host.complete(first.sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect((await st.get(`/assists/${second.id}/thread`)).body.turns).toEqual([
      expect.objectContaining({ id: first.id, status: "completed", request: "Train Qwen3.5-0.8B on alpaca", summary: "LoRA on the alpaca demo, 30 steps on GPU 0." }),
      expect.objectContaining({ id: second.id, status: "completed", request: "Make it 3 epochs instead", summary: "Now 3 epochs instead of 30 steps." }),
    ]);
    expect((await st.get(`/assists/${second.id}`)).body.draft.yaml).toContain("num_train_epochs: 3");
  });

  it("refuses to follow up a conversation it does not know", async () => {
    const st = await new Studio().ready();
    expect((await st.post("/assists", { kind: "configure", lang: "en", request: "more", follow: "a-unknown123" })).status).toBe(404);
  });
});
