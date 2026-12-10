/**
 * The work folder: where the workbench keeps its runs, datasets and drafts.
 *
 * Given a workbench over its own data folder (the default work folder) and a home folder,
 * when the user picks another folder in the page's settings,
 * then the handler checks it on this computer — absolute, no `..`, no link, a directory or
 * nothing yet, not a system folder, inside the home or the default folder unless confirmed —
 * makes it, keeps the choice in the workbench's state, and from then on puts every new run and
 * dataset there; the runs of the folder left behind stay where they are and come back with it.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FORM_YAML, Studio, tempDir } from "./helpers.js";

const settings = async (st: Studio) => (await st.get("/settings")).body;
const problemCodes = (reply: { body: any }) => (reply.body.problems as { code: string }[]).map((p) => p.code);

/** Runs a launched run to the end: its container exits 0. */
async function finish(st: Studio, run: string, root = st.runsRoot) {
  st.machine.finish(st.machine.containerOf(path.join(root, run))!.name, 0);
  await st.at(1000);
}

describe("the default work folder", () => {
  it("is the workbench's own data folder, with no runs yet and nothing to unlock", async () => {
    const st = await new Studio().ready();
    expect(await settings(st)).toEqual({ path: st.dataDir, isDefault: true, defaultPath: st.dataDir, home: st.home, runs: 0, recent: [], locked: false, working: [], fellBack: null });
  });
});

describe("choosing a work folder", () => {
  it("makes the folder with its runs, datasets and drafts, keeps the choice across a restart, and starts new runs there", async () => {
    const st = await new Studio().ready();
    const chosen = path.join(st.home, "experiments", "lf");
    const res = await st.put("/settings", { path: chosen });
    expect(res.status).toBe(200);
    expect(res.body.settings).toMatchObject({ path: chosen, isDefault: false, runs: 0 });
    for (const sub of ["runs", "datasets", "drafts"]) expect(fs.statSync(path.join(chosen, sub)).isDirectory()).toBe(true);
    expect((st.host.state as { workRoot: string }).workRoot).toBe(chosen);

    st.boot();
    expect((await st.get("/paths")).body).toEqual({
      workDir: chosen,
      runsRoot: path.join(chosen, "runs"),
      datasetsDir: path.join(chosen, "datasets"),
      draftsDir: path.join(chosen, "drafts"),
    });
    expect((await st.launch("in-new-folder")).status).toBe(201);
    expect(fs.readFileSync(path.join(chosen, "runs", "in-new-folder", "config.yaml"), "utf8")).toContain(path.join(chosen, "runs", "in-new-folder"));
    expect(fs.existsSync(path.join(st.runsRoot, "in-new-folder"))).toBe(false);
  });

  it("reads a leading ~ as the home folder and drops a trailing slash", async () => {
    const st = await new Studio().ready();
    const check = (await st.post("/settings/check", { path: "~/data/lf/" })).body;
    expect(check).toMatchObject({ path: path.join(st.home, "data", "lf"), problems: [], needsConfirm: false, exists: false });
  });

  it("counts the runs a folder already holds before it is used", async () => {
    const st = await new Studio().ready();
    const existing = path.join(st.home, "old-lf");
    fs.mkdirSync(path.join(existing, "runs", "a"), { recursive: true });
    fs.mkdirSync(path.join(existing, "runs", "b"), { recursive: true });
    expect((await st.post("/settings/check", { path: existing })).body).toMatchObject({ exists: true, runs: 2 });
  });

  it("asks for a confirmation outside the home and default folders, and takes the folder once confirmed", async () => {
    const st = await new Studio().ready();
    const outside = path.join(tempDir("lf-disk-"), "lf");
    expect((await st.post("/settings/check", { path: outside })).body).toMatchObject({ problems: [], needsConfirm: true });
    const refused = await st.put("/settings", { path: outside });
    expect(refused.status).toBe(400);
    expect(problemCodes(refused)).toEqual(["confirm_needed"]);
    expect((await settings(st)).path).toBe(st.dataDir);

    const taken = await st.put("/settings", { path: outside, confirm: true });
    expect(taken.status).toBe(200);
    expect(taken.body.settings.path).toBe(outside);
  });

  it("refuses a relative path, a .. segment, a file in the way, the filesystem root and a system folder", async () => {
    const st = await new Studio().ready();
    const file = path.join(st.home, "notes.txt");
    fs.writeFileSync(file, "x");
    const codes = async (p: string) => problemCodes(await st.post("/settings/check", { path: p }));
    expect(await codes("data/lf")).toEqual(["not_absolute"]);
    expect(await codes(`${st.home}/a/../../etc`)).toEqual(["dot_segments"]);
    expect(await codes(path.join(file, "lf"))).toEqual(["not_dir"]);
    expect(await codes("/")).toContain("system");
    expect(await codes("/etc/lf")).toContain("system");
    expect((await st.put("/settings", { path: "/etc/lf", confirm: true })).status).toBe(400);
    expect(fs.existsSync(path.join(st.home, "data"))).toBe(false);
  });

  it("refuses a path through a link and names the real folder to use instead", async () => {
    const st = await new Studio().ready();
    const real = path.join(st.home, "big-disk");
    fs.mkdirSync(real);
    fs.symlinkSync(real, path.join(st.home, "shortcut"));
    const check = (await st.post("/settings/check", { path: path.join(st.home, "shortcut", "lf") })).body;
    expect(check.problems).toEqual([{ code: "link", value: path.join(fs.realpathSync(real), "lf") }]);
    expect((await st.put("/settings", { path: path.join(st.home, "shortcut", "lf") })).status).toBe(400);
    expect(fs.existsSync(path.join(real, "lf"))).toBe(false);
  });

  it("refuses a folder inside the workbench's own runs, datasets or drafts folder", async () => {
    const st = await new Studio().ready();
    const res = await st.post("/settings/check", { path: path.join(st.runsRoot, "nested") });
    expect(res.body.problems).toEqual([{ code: "nested", value: st.runsRoot }]);
  });
});

describe("while something is under way", () => {
  it("keeps the folder while a run is queued or running, and lets it change once the run ends", async () => {
    const st = await new Studio().ready();
    await st.launch("busy-run");
    expect((await settings(st)).locked).toBe(true);
    const refused = await st.put("/settings", { path: path.join(st.home, "elsewhere") });
    expect(refused.status).toBe(409);
    expect(refused.body.error.code).toBe("folder_busy");

    await finish(st, "busy-run");
    expect((await settings(st)).locked).toBe(false);
    expect((await st.put("/settings", { path: path.join(st.home, "elsewhere") })).status).toBe(200);
  });

  it("keeps the folder while an AI assist is working", async () => {
    const st = await new Studio().ready();
    const { assist } = (await st.post("/assists", { kind: "configure", lang: "en", request: "train something", yaml: FORM_YAML })).body;
    expect((await st.put("/settings", { path: path.join(st.home, "elsewhere") })).status).toBe(409);
    st.host.complete(assist.sessionId, "Done.");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect((await st.put("/settings", { path: path.join(st.home, "elsewhere") })).status).toBe(200);
  });
});

describe("the folders left behind", () => {
  it("keep their runs: listed as recent folders with their run counts, and shown again when switched back", async () => {
    const st = await new Studio().ready();
    await st.launch("first");
    await finish(st, "first");
    const second = path.join(st.home, "second");
    await st.put("/settings", { path: second });
    expect((await st.get("/runs")).body.runs).toEqual([]);
    expect((await settings(st)).recent).toEqual([{ path: st.dataDir, isDefault: true, runs: 1 }]);

    await st.launch("second-run");
    await finish(st, "second-run", path.join(second, "runs"));
    const back = await st.put("/settings", { path: null });
    expect(back.body.settings).toMatchObject({ path: st.dataDir, isDefault: true, runs: 1, recent: [{ path: second, isDefault: false, runs: 1 }] });
    const runs = (await st.get("/runs")).body.runs;
    expect(runs.map((r: { name: string }) => r.name)).toEqual(["first"]);
    // The run the workbench started there is still its own: started from the workbench, done.
    expect(runs[0]).toMatchObject({ status: "done", launch: { origin: "workbench" } });
  });

  it("lists a folder used before that has since been removed as no longer there", async () => {
    const st = await new Studio().ready();
    const gone = path.join(st.home, "gone-later");
    await st.put("/settings", { path: gone });
    await st.put("/settings", { path: null });
    fs.rmSync(gone, { recursive: true });
    expect((await settings(st)).recent).toEqual([{ path: gone, isDefault: false, runs: null }]);
  });

  it("gives way to the default folder when the chosen one is removed, and says so", async () => {
    const st = await new Studio().ready();
    const chosen = path.join(st.home, "gone");
    await st.put("/settings", { path: chosen });
    fs.rmSync(chosen, { recursive: true });
    st.boot();
    expect(await settings(st)).toMatchObject({ path: st.dataDir, isDefault: true, fellBack: chosen });
    expect((await st.get("/paths")).body.runsRoot).toBe(st.runsRoot);
  });

  it("reads a state document from 0.2, which had no work folder: its runs are the default folder's", async () => {
    const st = await new Studio().ready();
    fs.mkdirSync(path.join(st.runsRoot, "old-run"));
    fs.writeFileSync(path.join(st.runsRoot, "old-run", "config.yaml"), FORM_YAML);
    st.host.state = {
      jobs: {
        "old-run": { run: "old-run", runner: "docker", gpus: [0], state: "ended", queuedAt: "2026-12-01T10:00:00.000Z", startedAt: "2026-12-01T10:00:01.000Z", endedAt: "2026-12-01T11:00:00.000Z", image: "llamafactory:cu128", container: "lf-old-run-abcdef", pid: null, procStart: null, stopped: true },
      },
      queue: [],
      assists: {},
      images: {},
    };
    st.boot();
    expect(await settings(st)).toMatchObject({ path: st.dataDir, isDefault: true, runs: 1 });
    const [run] = (await st.get("/runs")).body.runs;
    expect(run).toMatchObject({ name: "old-run", launch: { origin: "workbench", gpus: [0] } });
  });
});
