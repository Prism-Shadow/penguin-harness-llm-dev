/**
 * Starting, queueing, stopping and reconciling runs, through the routes the page calls.
 *
 * Given a computer with two RTX 5090s, Docker and LlamaFactory images (the fake machine),
 * when the user starts runs from the launch form, stops them, or the server restarts,
 * then each run starts detached in a container (or a process group of llamafactory-cli) on the
 * GPUs it asked for, a run whose GPU is busy waits in the queue and starts when it frees, Stop
 * ends it and says so in its log, and none of it is lost across a restart.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { RUN_SCRIPT } from "../workbenches/llamaboard/lib/launch-args.js";
import { STOP_MARKER_LINE } from "../workbenches/llamaboard/lib/run-status.js";
import { FakeMachine } from "./fake-machine.js";
import { FORM_YAML, Studio, tempDir } from "./helpers.js";

const containerOf = (st: Studio, run: string) => st.machine.containerOf(path.join(st.runsRoot, run));

/** A computer that runs llamafactory-cli, which has no demo data: the run uses a dataset of the user's. */
async function cliStudio(): Promise<Studio> {
  const st = await new Studio({ machine: new FakeMachine({ cli: "/usr/local/bin/llamafactory-cli" }) }).ready();
  fs.writeFileSync(path.join(st.datasetsDir, "mine.json"), JSON.stringify([{ instruction: "q", input: "", output: "a" }]));
  return st;
}
const CLI_YAML = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: mine");

describe("starting a run", () => {
  it("hands the run the server's HTTP proxy but not ALL_PROXY, a SOCKS proxy the image's httpx cannot use", async () => {
    const st = await new Studio({ env: { HF_HOME: path.join(tempDir(), "hf"), https_proxy: "http://127.0.0.1:7890", ALL_PROXY: "socks5://127.0.0.1:7890", all_proxy: "socks5://127.0.0.1:7890" } }).ready();
    expect((await st.launch("behind-proxy", [0])).status).toBe(201);
    const [args] = st.machine.dockerRuns();
    expect(args).toContain("https_proxy");
    expect(args).not.toContain("ALL_PROXY");
    expect(args).not.toContain("all_proxy");
  });

  it("trains with torch's expandable CUDA segments, in Docker and with llamafactory-cli, unless the server sets its own allocator config", async () => {
    const st = await new Studio().ready();
    expect((await st.launch("docker-run", [0])).status).toBe(201);
    expect(st.machine.dockerRuns()[0]).toContain("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True");

    const cli = await cliStudio();
    expect((await cli.launch("cli-run", [0], CLI_YAML)).status).toBe(201);
    expect(cli.machine.calls.find((c) => c.cmd === "sh")!.env?.PYTORCH_CUDA_ALLOC_CONF).toBe("expandable_segments:True");

    const own = await new Studio({ env: { HF_HOME: path.join(tempDir(), "hf"), PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:128" } }).ready();
    expect((await own.launch("own-conf", [0])).status).toBe(201);
    expect(own.machine.dockerRuns()[0]).toContain("PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128");
  });

  it("starts it detached in a container of the image that runs on these GPUs, with its config saved as written but output_dir forced", async () => {
    const dataDir = tempDir();
    const hfHome = path.join(dataDir, "hf-home");
    const st = await new Studio({ dataDir, env: { HF_HOME: hfHome, HF_ENDPOINT: "https://mirror.example" } }).ready();
    const res = await st.launch("qwen-lora", [0]);
    expect(res.status).toBe(201);
    expect(res.body.run).toMatchObject({ name: "qwen-lora", status: "running", launch: { origin: "workbench", runner: "docker", gpus: [0] }, canStop: true, canDelete: false });

    const runDir = path.join(st.runsRoot, "qwen-lora");
    const [args] = st.machine.dockerRuns();
    expect(args!.slice(0, 4)).toEqual(["run", "-d", "--rm", "--init"]);
    expect(args).toContain(`penguin.llamafactory.run=${runDir}`);
    expect(args![args!.indexOf("--gpus") + 1]).toBe("device=0");
    expect(args![args!.indexOf("--user") + 1]).toBe("1002:1002");
    expect(args).toContain(`${runDir}:${runDir}`);
    expect(args).toContain(`${st.datasetsDir}:${st.datasetsDir}:ro`);
    expect(args).toContain(`${hfHome}:/hf`);
    expect(args!.slice(-4)).toEqual(["llamafactory:cu128", "sh", "-c", RUN_SCRIPT]);
    // A Hub mirror is passed by name only: Docker copies the value from its own environment.
    expect(args).toContain("HF_ENDPOINT");
    expect(args!.join(" ")).not.toContain("mirror.example");

    const saved = st.read("qwen-lora", "config.yaml");
    expect(saved).toContain("model_name_or_path: Qwen/Qwen3.5-0.8B");
    expect(saved).toContain(`output_dir: '${runDir}'`);
    expect(saved).toContain("dataset_dir: '/app/data'");
    expect(JSON.parse(st.read("qwen-lora", "launch.json"))).toMatchObject({ runner: "docker", gpus: [0], image: "llamafactory:cu128" });
  });

  it("reads the run as done once its container exits with status 0, and failed with another", async () => {
    const st = await new Studio().ready();
    await st.launch("good", [0]);
    await st.launch("bad", [1]);
    st.machine.finish(containerOf(st, "good")!.name, 0);
    st.append("bad", "running_log.txt", "Traceback (most recent call last):\nValueError: Template qwen3_5x does not exist.\n");
    st.machine.finish(containerOf(st, "bad")!.name, 1);
    expect(await st.run("good")).toMatchObject({ status: "done", canStop: false, canDelete: true });
    expect(await st.run("bad")).toMatchObject({ status: "failed", failure: { kind: "template", line: "ValueError: Template qwen3_5x does not exist." } });
  });

  it("starts a CLI run as a detached process group in the run folder when llamafactory-cli is on PATH", async () => {
    const st = await cliStudio();
    expect((await st.launch("cli-run", [0, 1], CLI_YAML)).status).toBe(201);
    const spawn = st.machine.calls.find((c) => c.cmd === "sh")!;
    expect(spawn.args).toEqual(["-c", RUN_SCRIPT]);
    expect(spawn.env?.CUDA_VISIBLE_DEVICES).toBe("0,1");
    expect(await st.run("cli-run")).toMatchObject({ status: "running", launch: { runner: "cli", gpus: [0, 1] } });
    const pid = [...st.machine.procs.keys()][0]!;
    st.machine.finishPid(pid, 0);
    expect(await st.run("cli-run")).toMatchObject({ status: "done" });
  });

  it("writes Docker's refusal into the run's log and reads the run as failed", async () => {
    const st = await new Studio().ready();
    st.machine.failNextRun = 'docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]].';
    await st.launch("no-runtime", [0]);
    expect(st.read("no-runtime", "running_log.txt")).toContain("llamafactory-cli exited with status 125");
    expect(await st.run("no-runtime")).toMatchObject({ status: "failed", failure: { kind: "docker" } });
  });

  it("never overwrites a run: a name that exists is refused", async () => {
    const st = await new Studio().ready();
    await st.launch("once", [0]);
    const again = await st.launch("once", [1]);
    expect(again.status).toBe(400);
    expect(again.body.problems).toContainEqual({ code: "run_exists", value: "once" });
    expect(st.machine.dockerRuns()).toHaveLength(1);
  });
});

describe("the queue", () => {
  it("queues a run whose GPU is busy and starts it when that GPU frees, while a run on a free GPU starts at once", async () => {
    const st = await new Studio().ready();
    await st.launch("first", [0]);
    const second = await st.launch("second", [0]);
    expect(second.body.run).toMatchObject({ status: "queued", launch: { gpus: [0] }, canStop: true });
    expect((await st.launch("other", [1])).body.run.status).toBe("running");
    expect(st.pendingTimers()).toBe(1);

    st.machine.finish(containerOf(st, "first")!.name, 0);
    await st.at(15_000);
    expect(await st.run("second")).toMatchObject({ status: "running", launch: { runner: "docker", gpus: [0] } });
    expect(st.pendingTimers()).toBe(0);
  });

  it("treats a GPU another process computes on as busy", async () => {
    const st = await new Studio({ machine: new FakeMachine({ gpus: [{ index: 0, external: 1 }, { index: 1 }] }) }).ready();
    expect((await st.launch("waits", [0])).body.run.status).toBe("queued");
    const env = (await st.get("/env")).body;
    expect(env.gpus[0]).toMatchObject({ index: 0, run: "waits", external: false });
    st.machine.gpus[0]!.external = 0;
    await st.at(15_000);
    expect((await st.run("waits")).status).toBe("running");
  });

  it("keeps a run that needs two GPUs from being starved by runs that need one", async () => {
    const st = await new Studio().ready();
    await st.launch("a", [0]);
    expect((await st.launch("both", [0, 1])).body.run.status).toBe("queued");
    // GPU 1 is free, but the run first in line waits for it.
    expect((await st.launch("c", [1])).body.run.status).toBe("queued");
    st.machine.finish(containerOf(st, "a")!.name, 0);
    await st.at(15_000);
    expect((await st.run("both")).status).toBe("running");
    expect(containerOf(st, "both")!.args[containerOf(st, "both")!.args.indexOf("--gpus") + 1]).toBe('"device=0,1"');
    expect((await st.run("c")).status).toBe("queued");
  });
});

describe("stopping a run", () => {
  it("stops a container, says so in its log, frees its GPU for the next run in line", async () => {
    const st = await new Studio().ready();
    await st.launch("long", [0]);
    await st.launch("next", [0]);
    const res = await st.post("/runs/long/stop");
    expect(res.body.run).toMatchObject({ status: "stopped", canStop: false, canDelete: true });
    expect(st.machine.calls.some((c) => c.cmd === "docker" && c.args[0] === "stop")).toBe(true);
    expect(st.read("long", "running_log.txt")).toContain(STOP_MARKER_LINE);
    expect((await st.run("next")).status).toBe("running");
  });

  it("signals a CLI run's process group, never a pid read from the run's folder", async () => {
    const st = await cliStudio();
    expect((await st.launch("cli-run", [0], CLI_YAML)).status).toBe(201);
    const pid = [...st.machine.procs.keys()][0]!;
    // The Agent can write the run folder; what it writes there names nothing to kill.
    st.write("cli-run", "launch.json", JSON.stringify({ pid: 1 }));
    await st.post("/runs/cli-run/stop");
    expect(st.machine.signals).toEqual([{ pid, signal: "SIGTERM" }]);
    expect(await st.run("cli-run")).toMatchObject({ status: "stopped" });
  });

  it("takes a queued run out of the queue", async () => {
    const st = await new Studio().ready();
    await st.launch("a", [0]);
    await st.launch("b", [0]);
    expect((await st.post("/runs/b/stop")).body.run.status).toBe("stopped");
    st.machine.finish(containerOf(st, "a")!.name, 0);
    await st.at(15_000);
    expect((await st.run("b")).status).toBe("stopped");
    expect(st.machine.dockerRuns()).toHaveLength(1);
  });

  it("stops a container the Agent started with the run label, and refuses a run it cannot stop", async () => {
    const st = await new Studio().ready();
    st.write("agent-run", "config.yaml", FORM_YAML);
    st.machine.containers.set("lf-agent-run", { name: "lf-agent-run", runDir: path.join(st.runsRoot, "agent-run"), gpus: [1], args: [] });
    expect(await st.run("agent-run")).toMatchObject({ status: "running", launch: { origin: "agent" }, canStop: true });
    expect((await st.post("/runs/agent-run/stop")).status).toBe(200);
    expect(st.machine.containers.has("lf-agent-run")).toBe(false);

    st.write("shell-run", "running_log.txt", "training\n");
    expect(await st.run("shell-run")).toMatchObject({ status: "running", launch: null, canStop: false });
    expect(await st.post("/runs/shell-run/stop")).toMatchObject({ status: 409, body: { error: { code: "not_stoppable" } } });
  });
});

describe("a restart", () => {
  it("keeps running what still runs, ends what went away, and starts what the queue allows", async () => {
    const st = await new Studio().ready();
    await st.launch("survives", [0]);
    await st.launch("gone", [1]);
    await st.launch("waiting", [1]);
    // The server goes down; meanwhile the container on GPU 1 ends without anyone watching.
    st.machine.finish(containerOf(st, "gone")!.name, 0);
    st.boot();
    expect(await st.run("survives")).toMatchObject({ status: "running" });
    expect(await st.run("gone")).toMatchObject({ status: "done" });
    expect(await st.run("waiting")).toMatchObject({ status: "running", launch: { gpus: [1] } });
  });

  it("does not mistake a reused pid for the CLI run that had it", async () => {
    const st = await cliStudio();
    expect((await st.launch("cli-run", [0], CLI_YAML)).status).toBe(201);
    const proc = [...st.machine.procs.values()][0]!;
    proc.token = "someone-else";
    st.boot();
    expect(await st.run("cli-run")).toMatchObject({ status: "stopped", canStop: false });
  });
});

describe("deleting and retraining", () => {
  it("deletes an ended run's folder, and refuses one that still runs", async () => {
    const st = await new Studio().ready();
    await st.launch("busy", [0]);
    expect(await st.call("DELETE", "/runs/busy")).toMatchObject({ status: 409, body: { error: { code: "run_live" } } });
    st.machine.finish(containerOf(st, "busy")!.name, 0);
    expect((await st.call("DELETE", "/runs/busy")).status).toBe(200);
    expect(fs.existsSync(path.join(st.runsRoot, "busy"))).toBe(false);
    expect((await st.get("/runs")).body.runs).toEqual([]);
  });

  it("opens Retrain with the run's config as the checklist edits it, under the next free name and on its GPUs", async () => {
    const st = await new Studio().ready();
    await st.launch("qwen-lora", [1]);
    expect((await st.get("/runs/qwen-lora/retrain")).body).toMatchObject({ name: "qwen-lora-2", gpus: [1] });
    st.dir("qwen-lora-2");
    const draft = (await st.get("/runs/qwen-lora/retrain")).body;
    expect(draft.name).toBe("qwen-lora-3");
    expect(draft.gpus).toEqual([1]);
    expect(draft.yaml).toContain("dataset_dir: <builtin>");
    expect(draft.yaml).not.toContain("output_dir");
    // The old run stays as it was.
    expect(st.read("qwen-lora", "config.yaml")).toContain("output_dir:");
  });
});
