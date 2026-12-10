/**
 * An AI task nobody watches must not hold the workbench for good.
 *
 * Given assists whose Sessions the workbench lost sight of (the fake host drops a subscription the
 * way the server does after its idle window or a restart) or whose run was deleted,
 * when the page reads the work folder settings or deletes the run,
 * then the handler settles every assist whose Session has ended, names the ones still working so
 * the page can stop them, and ends a deleted run's assists — handing their Sessions back for the
 * page to stop — so the work folder unlocks. And the assists' prompts keep them off destructive
 * commands, which would wait on the user's approval.
 */
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FORM_YAML, Studio } from "./helpers.js";

const settings = async (st: Studio) => (await st.get("/settings")).body;

describe("an assist whose Session ended unseen", () => {
  it("is settled when the page reads the settings, and the work folder unlocks", async () => {
    const st = await new Studio().ready();
    const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "train something", yaml: FORM_YAML })).body;
    expect(await settings(st)).toMatchObject({ locked: true, working: [{ id: assist.id, kind: "configure", run: null, sessionId: assist.sessionId }] });

    st.host.dropSubscriptions(assist.sessionId);
    st.host.complete(assist.sessionId, "Done.");
    expect(await settings(st)).toMatchObject({ locked: false, working: [] });
    expect((await st.put("/settings", { path: path.join(st.home, "elsewhere") })).status).toBe(200);
  });

  it("stays named while its Session still runs — waiting on an approval, say — so the page can offer Stop", async () => {
    const st = await new Studio().ready();
    const { assist } = (await st.post("/assists", { kind: "prepare", lang: "en" })).body;
    st.host.dropSubscriptions(assist.sessionId);
    expect(await settings(st)).toMatchObject({ locked: true, working: [{ id: assist.id, kind: "prepare" }] });
  });
});

describe("deleting a run", () => {
  it("ends the assists still working on it and hands their Sessions back to stop", async () => {
    const st = await new Studio().ready();
    await st.launch("broken", [0]);
    st.append("broken", "running_log.txt", "ValueError: Template qwen3_5x does not exist.\n");
    st.machine.finish(st.machine.containerOf(path.join(st.runsRoot, "broken"))!.name, 1);
    const { assist } = (await st.post("/assists", { kind: "diagnose", run: "broken", lang: "en" })).body;
    expect((await settings(st)).locked).toBe(true);

    const res = await st.call("DELETE", "/runs/broken");
    expect(res.body).toEqual({ deleted: "broken", abandoned: [assist.sessionId] });
    expect((await st.get(`/assists/${assist.id}`)).body.assist).toMatchObject({ status: "failed", error: "The run broken was deleted." });
    expect(await settings(st)).toMatchObject({ locked: false, working: [] });
  });
});

describe("what the assists are told about the machine", () => {
  it("keeps every assist off destructive commands, and a configure turn on its request", async () => {
    const st = await new Studio().ready();
    const configure = (await st.post("/assists", { kind: "configure", lang: "en", request: "train something", yaml: FORM_YAML })).body.assist;
    const prompt = st.host.session(configure.sessionId).prompts[0]!;
    expect(prompt).toContain("Never run destructive commands: no `rm -rf`");
    expect(prompt).toContain("Do not investigate earlier runs or their failures");
    expect(prompt).toContain("do not copy, move or repair model caches");
    const prepare = (await st.post("/assists", { kind: "prepare", lang: "en" })).body.assist;
    expect(st.host.session(prepare.sessionId).prompts[0]).toContain("Never run destructive commands");
  });
});
