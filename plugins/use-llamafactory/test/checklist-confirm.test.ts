/**
 * The checklist and its confirm: the user's consent that starts a run.
 *
 * Given an AI turn that drafted a run (the fake host's Session, the draft files the Agent wrote),
 * when the page shows it as a checklist, the user edits it and presses 「确认并开始训练」,
 * then each row carries the Agent's one line of why, an edit the launch would refuse comes back on
 * its row, and the confirm starts exactly one run with the edited values — never before the
 * confirm, never twice — answering with a link that opens the run's task, which the thread's turn
 * carries from then on.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { changedRows, rowOf } from "../workbenches/llamaboard/ui/checklist.js";
import { parsePlace } from "../workbenches/llamaboard/ui/place.js";
import { FORM_YAML, Studio, tempDir } from "./helpers.js";

/** The data folder the host gives the workbench of Agent a1 in Project p1. */
const agentDataDir = () => path.join(tempDir("lf-root-"), "projects", "p1", "agents", "a1", "app", "data", "llamaboard");
const LINK = "/app/p1/a1/llamaboard/main?at=%2Ftasks%2Frouter-12";

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

/** A configure turn whose Agent wrote `yaml` and `meta` as its draft; the assist's id. */
async function drafted(st: Studio, meta: Record<string, unknown> = { name: "router-lora", gpus: [0], summary: "LoRA on the alpaca demo, 30 steps on GPU 0." }, yaml = FORM_YAML): Promise<string> {
  const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "Train Qwen3.5-0.8B on alpaca for a few steps", yaml: FORM_YAML, gpus: [0] })).body;
  fs.writeFileSync(path.join(st.draftsDir, `${assist.id}.yaml`), yaml);
  fs.writeFileSync(path.join(st.draftsDir, `${assist.id}.json`), JSON.stringify(meta));
  st.host.complete(assist.sessionId, "Done.");
  await settle();
  return assist.id;
}

/** What the user confirms after changing the length from 30 steps to 12, the name and the GPU. */
const EDITED = { yaml: FORM_YAML.replace("max_steps: 30", "max_steps: 12"), name: "router-12", gpus: [1] };

describe("a drafted checklist", () => {
  it("carries the Agent's one line of why per row and its estimate, dropping a why that is too long or not text", async () => {
    const st = await new Studio().ready();
    const id = await drafted(st, {
      name: "router-lora",
      gpus: [0],
      summary: "A short LoRA run on the alpaca demo.",
      why: { model: "Small enough to train in minutes.", dataset: 42, learning_rate: "x".repeat(121), batch: "Fits one GPU.", colour: "blue" },
      estimate: "about 3 min",
    });
    const got = (await st.get(`/assists/${id}`)).body;
    expect(got.why).toEqual({ model: "Small enough to train in minutes.", batch: "Fits one GPU." });
    expect(got.estimate).toBe("about 3 min");
    expect(got.started).toBeNull();
  });

  it("starts nothing until the user confirms it", async () => {
    const st = await new Studio().ready();
    await drafted(st);
    expect((await st.get("/runs")).body.runs).toEqual([]);
    expect(st.machine.dockerRuns()).toEqual([]);
  });

  it("puts what the launch would refuse on the row the user edited, and a confirm of it starts nothing", async () => {
    const st = await new Studio().ready();
    const id = await drafted(st);
    const bad = { ...EDITED, yaml: EDITED.yaml.replace("Qwen/Qwen3.5-0.8B", "/models/qwen") };
    const { problems } = (await st.post("/config/check", bad)).body;
    expect(problems.map(rowOf)).toContain("model");

    const res = await st.post(`/assists/${id}/confirm`, bad);
    expect(res).toMatchObject({ status: 400, body: { error: { code: "config_refused" } } });
    expect(res.body.problems.map(rowOf)).toContain("model");
    expect((await st.get("/runs")).body.runs).toEqual([]);
    expect((await st.get(`/assists/${id}`)).body.started).toBeNull();
  });
});

describe("「确认并开始训练」", () => {
  it("starts exactly one run with the edited values, and answers with a link that opens its task", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    const id = await drafted(st);
    const res = await st.post(`/assists/${id}/confirm`, EDITED);
    expect(res.status).toBe(201);
    expect(res.body.run).toMatchObject({ name: "router-12", status: "running" });
    expect(res.body.link).toBe(LINK);
    expect(st.read("router-12", "config.yaml")).toContain("max_steps: 12");
    expect(JSON.parse(st.read("router-12", "launch.json"))).toMatchObject({ gpus: [1] });
    expect(st.machine.dockerRuns()).toHaveLength(1);

    const at = new URL(res.body.link, "http://app.invalid").searchParams.get("at")!;
    expect(parsePlace(at)).toMatchObject({ view: "task", run: "router-12" });
  });

  it("refuses a second confirm of the same checklist, and there is still one run", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    const id = await drafted(st);
    expect((await st.post(`/assists/${id}/confirm`, EDITED)).status).toBe(201);
    const again = await st.post(`/assists/${id}/confirm`, { ...EDITED, name: "router-13" });
    expect(again).toMatchObject({ status: 409, body: { error: { code: "already_started" }, run: "router-12", link: LINK } });
    expect((await st.get("/runs")).body.runs.map((r: { name: string }) => r.name)).toEqual(["router-12"]);
    expect(st.machine.dockerRuns()).toHaveLength(1);
  });

  it("shows the started turn in the thread as the run started, read-only, with its link", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    const id = await drafted(st);
    await st.post(`/assists/${id}/confirm`, EDITED);
    const [turn] = (await st.get(`/assists/${id}/thread`)).body.turns;
    expect(turn).toMatchObject({ id, status: "completed", started: { run: "router-12", link: LINK }, problems: [] });
    expect(turn.draft).toMatchObject({ name: "router-12", gpus: [1] });
    expect(turn.draft.yaml).toContain("max_steps: 12");
  });

  it("keeps the Agent's checklist beside it, so only the rows the user changed lose the Agent's reason", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    const id = await drafted(st);
    const [before] = (await st.get(`/assists/${id}/thread`)).body.turns;
    expect(before.suggested).toEqual(before.draft);
    expect(changedRows(before.suggested, before.draft).size).toBe(0);

    await st.post(`/assists/${id}/confirm`, EDITED);
    const [after] = (await st.get(`/assists/${id}/thread`)).body.turns;
    expect(after.suggested).toMatchObject({ name: "router-lora", gpus: [0] });
    expect(after.suggested.yaml).toContain("max_steps: 30");
    expect([...changedRows(after.suggested, after.draft)].sort()).toEqual(["gpu", "length", "name"]);
  });

  it("does not count the Agent's run name as changed once the run it named has taken it", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    const id = await drafted(st);
    await st.post(`/assists/${id}/confirm`, { ...EDITED, name: "router-lora" });
    const [turn] = (await st.get(`/assists/${id}/thread`)).body.turns;
    expect(turn.suggested.name).toBe("router-lora");
    expect([...changedRows(turn.suggested, turn.draft)].sort()).toEqual(["gpu", "length"]);
  });

  it("tells the Agent, on the next message, that the runs it started are fixed", async () => {
    const st = await new Studio().ready();
    const id = await drafted(st);
    await st.post(`/assists/${id}/confirm`, EDITED);
    const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "Now try 3 epochs", yaml: EDITED.yaml, follow: id })).body;
    const prompt = st.host.session(assist.sessionId).prompts[1]!;
    expect(prompt).toContain("already started these runs from earlier checklists in this conversation: router-12");
    expect(prompt).toContain("do NOT start training");
  });

  it("refuses a confirm when there is no finished checklist", async () => {
    const st = await new Studio().ready();
    const running = (await st.post("/assists", { kind: "configure", lang: "en", request: "train something", yaml: FORM_YAML, gpus: [0] })).body.assist;
    expect((await st.post(`/assists/${running.id}/confirm`, EDITED)).body.error.code).toBe("not_ready_to_confirm");
    const prepare = (await st.post("/assists", { kind: "prepare", lang: "en" })).body.assist;
    st.host.complete(prepare.sessionId, "Pulled the image.");
    await settle();
    expect(await st.post(`/assists/${prepare.id}/confirm`, EDITED)).toMatchObject({ status: 409, body: { error: { code: "not_ready_to_confirm" } } });
    expect((await st.post("/assists/a-unknown123/confirm", EDITED)).status).toBe(404);
    expect((await st.get("/runs")).body.runs).toEqual([]);
  });
});

describe("「让 AI 看看」's fix", () => {
  it("starts the fixed run when the user confirms the checklist under the cause", async () => {
    const st = await new Studio().ready();
    await st.launch("broken", [0]);
    st.append("broken", "running_log.txt", "Traceback (most recent call last):\nValueError: Template qwen3_5x does not exist.\n");
    st.machine.finish(st.machine.containerOf(path.join(st.runsRoot, "broken"))!.name, 1);

    const { assist } = (await st.post("/assists", { kind: "diagnose", run: "broken", lang: "en" })).body;
    fs.writeFileSync(path.join(st.draftsDir, `${assist.id}.yaml`), FORM_YAML);
    fs.writeFileSync(path.join(st.draftsDir, `${assist.id}.json`), JSON.stringify({ name: "broken-2", gpus: [0], summary: "The template name was wrong; it is qwen3_5." }));
    st.host.complete(assist.sessionId, "Done.");
    await settle();

    const { draft } = (await st.get(`/assists/${assist.id}`)).body;
    expect(draft).toMatchObject({ name: "broken-2", gpus: [0] });
    const res = await st.post(`/assists/${assist.id}/confirm`, draft);
    expect(res.status).toBe(201);
    expect(st.read("broken-2", "config.yaml")).toMatch(/^template: qwen3_5$/m);
    expect((await st.get(`/assists/${assist.id}`)).body.started).toMatchObject({ run: "broken-2" });
  });
});

describe("a run started from Retrain's checklist", () => {
  it("answers with the link to its task, and with none outside an Agent's data folder", async () => {
    const st = await new Studio({ dataDir: agentDataDir() }).ready();
    expect((await st.launch("router-12", [0])).body.link).toBe(LINK);
    const plain = await new Studio().ready();
    expect((await plain.launch("router-12", [0])).body.link).toBeNull();
  });
});
