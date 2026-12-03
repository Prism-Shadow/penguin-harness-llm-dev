/**
 * The test harness: a host whose state is a variable, a temp data folder, a package directory
 * with a bundled dataset, and the two fakes at the machine boundary — a Docker CLI that keeps
 * its containers in memory, and a `uv` executable written per test that plays a pipeline command
 * as a real detached process.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { makeContext } from "../workbenches/router_lab/index.js";
import type { Fetch } from "../workbenches/router_lab/lib/deploy.js";
import type { CommandResult, Exec } from "../workbenches/router_lab/lib/exec.js";
import { nodeExec } from "../workbenches/router_lab/lib/exec.js";
import type { Ctx, Response } from "../workbenches/router_lab/lib/routes.js";
import { handle } from "../workbenches/router_lab/lib/routes.js";

export function tempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), `router-lab-${prefix}-`));
}

export interface Container {
  name: string;
  argv: string[];
  running: boolean;
  exitCode: number;
  oom: boolean;
  jobDir: string;
}

/** A Docker CLI in memory: `run -d`, `inspect`, `stop`, `rm`, `image inspect`, `version`. */
export class FakeDocker {
  readonly containers = new Map<string, Container>();
  readonly calls: string[][] = [];
  imagePresent = true;

  run(args: readonly string[]): CommandResult {
    this.calls.push([...args]);
    const [verb, ...rest] = args;
    if (verb === "version") return { code: 0, stdout: "29.0.0\n", stderr: "" };
    if (verb === "image")
      return this.imagePresent
        ? { code: 0, stdout: rest.includes("{{json .RepoDigests}}") ? '["img@sha256:abc"]\n' : "sha256:abc\n", stderr: "" }
        : { code: 1, stdout: "", stderr: "No such image" };
    if (verb === "run") {
      const name = rest[rest.indexOf("--name") + 1]!;
      const mount = rest.find((a) => a.endsWith(":/work/job"))!;
      this.containers.set(name, { name, argv: [...args], running: true, exitCode: 0, oom: false, jobDir: mount.slice(0, -":/work/job".length) });
      return { code: 0, stdout: "c0ffee\n", stderr: "" };
    }
    if (verb === "inspect") {
      const c = this.containers.get(rest[rest.length - 1]!);
      if (!c) return { code: 1, stdout: "", stderr: "Error: No such object" };
      return { code: 0, stdout: `${JSON.stringify({ Running: c.running, Status: c.running ? "running" : "exited", ExitCode: c.exitCode, OOMKilled: c.oom })}\n`, stderr: "" };
    }
    if (verb === "stop") {
      const c = this.containers.get(rest[rest.length - 1]!);
      if (c) {
        c.running = false;
        c.exitCode = 143;
      }
      return { code: c ? 0 : 1, stdout: "", stderr: "" };
    }
    if (verb === "rm") {
      this.containers.delete(rest[rest.length - 1]!);
      return { code: 0, stdout: "", stderr: "" };
    }
    return { code: 1, stdout: "", stderr: `fake docker: ${verb} not supported` };
  }

  /** Ends a container the way the image's shell line does: its log, then its exit file. */
  finish(name: string, code: number, log = "", options: { writeExit?: boolean; oom?: boolean } = {}): void {
    const c = this.containers.get(name);
    if (!c) throw new Error(`no container ${name}`);
    if (log !== "") fs.appendFileSync(path.join(c.jobDir, "log.txt"), log);
    if (options.writeExit !== false) fs.writeFileSync(path.join(c.jobDir, "exit"), `${code}\n`);
    c.running = false;
    c.exitCode = code;
    c.oom = options.oom === true;
  }

  /** The one container whose name starts with `prefix`. */
  only(prefix: string): Container {
    const found = [...this.containers.values()].filter((c) => c.name.startsWith(prefix));
    if (found.length !== 1) throw new Error(`${found.length} containers named ${prefix}*`);
    return found[0]!;
  }
}

export function fakeExec(docker: FakeDocker): Exec {
  return {
    run: async (command, args, options) => (command === "docker" ? docker.run(args) : nodeExec.run(command, args, options)),
    spawnDetached: (script, options) => nodeExec.spawnDetached(script, options),
    alive: (pid, marker) => nodeExec.alive(pid, marker),
    killGroup: (pid, signal) => nodeExec.killGroup(pid, signal),
  };
}

/**
 * Writes an executable that stands in for `uv`: whatever `run --project … router-lab <cmd>` it
 * is called with, it runs `body` (a /bin/sh fragment; `$@` holds the full argument list). The
 * argument list is appended to `<dir>/argv.log`, one call per line.
 */
export function fakeUv(dir: string, body: string): string {
  const file = path.join(dir, `uv-${Math.random().toString(36).slice(2, 8)}`);
  fs.writeFileSync(file, `#!/bin/sh\nprintf '%s\\n' "$*" >> '${dir}/argv.log'\n${body}\n`, { mode: 0o755 });
  return file;
}

/** An executable standing in for the Docker CLI in detached jobs: it logs its arguments and exits 0. */
export function fakeDockerCli(dir: string): string {
  const file = path.join(dir, "fake-docker");
  if (!fs.existsSync(file)) fs.writeFileSync(file, `#!/bin/sh\nprintf '%s\\n' "$*" >> '${dir}/docker-argv.log'\nexit 0\n`, { mode: 0o755 });
  return file;
}

/** A plugin package directory: pipeline/pyproject.toml, tools/replay.py and a bundled dataset. */
export function fakePackage(dir: string): string {
  const pkg = path.join(dir, "package");
  fs.mkdirSync(path.join(pkg, "pipeline"), { recursive: true });
  fs.mkdirSync(path.join(pkg, "tools"), { recursive: true });
  fs.writeFileSync(path.join(pkg, "package.json"), JSON.stringify({ name: "@penguinharness/router-lab", version: "0.0.0" }));
  fs.writeFileSync(path.join(pkg, "pipeline", "pyproject.toml"), "[project]\nname = 'router-lab'\n");
  fs.writeFileSync(path.join(pkg, "tools", "replay.py"), "# replay\n");
  fs.writeFileSync(path.join(pkg, "tools", "score.py"), "# the router's scorer\n");
  writeDataset(path.join(pkg, "data"));
  return pkg;
}

export const IDS = { train: ["t1", "t2", "t3"], val: ["v1", "v2"], test: ["x1", "x2", "x3"] };

/** A labeled run in the pipeline's layout: three train, two val, three test items. */
export function writeDataset(dir: string): void {
  const lf = path.join(dir, "llamafactory");
  fs.mkdirSync(lf, { recursive: true });
  const info = Object.fromEntries(
    ["router_train", "router_val", "router_test"].map((name) => [name, { file_name: `${name}.json`, columns: { prompt: "instruction", query: "input", response: "output" } }]),
  );
  fs.writeFileSync(path.join(lf, "dataset_info.json"), JSON.stringify(info));
  for (const [split, ids] of Object.entries(IDS))
    fs.writeFileSync(
      path.join(lf, `router_${split}.json`),
      JSON.stringify(ids.map((id) => ({ id, instruction: "Rate how likely…", input: `question ${id}`, output: "0.33" }))),
    );
  const labeled = [
    ...IDS.train.map((id, i) => ({ id, source: "math500", flash_correct: i, hy4_correct: true, difficulty: (3 - i) / 3, split: "train" })),
    ...IDS.val.map((id) => ({ id, source: "math500", flash_correct: 2, hy4_correct: true, difficulty: 0.33, split: "val" })),
    ...IDS.test.map((id, i) => ({ id, source: "supergpqa", flash_correct: 3 - i, hy4_correct: true, difficulty: i / 3, split: "test" })),
  ];
  fs.writeFileSync(path.join(dir, "labeled.jsonl"), labeled.map((row) => JSON.stringify(row)).join("\n") + "\n");
  const outcome = (id: string, flashOk: boolean) => JSON.stringify({ id, source: "math500", flash: { correct: flashOk, cost_cny: 0.001 }, hy4: { correct: true, cost_cny: 0.01 } });
  fs.writeFileSync(path.join(dir, "outcomes_val.jsonl"), IDS.val.map((id, i) => outcome(id, i === 0)).join("\n") + "\n");
  fs.writeFileSync(path.join(dir, "outcomes_test.jsonl"), IDS.test.map((id, i) => outcome(id, i !== 2)).join("\n") + "\n");
  fs.writeFileSync(
    path.join(dir, "stats.json"),
    JSON.stringify({
      spend_cny: 12.5,
      by_source: {
        math500: { complete: 5, flash_first_acc: 0.6, flash_mean_acc: 0.55, hy4_acc: 1, flash_3of3: 0.2, flash_0of3: 0.2, flash_mixed: 0.6, label_hist: { "0.00": 1, "0.33": 3, "0.67": 1, "1.00": 0 }, spend_cny: 7 },
      },
      gates: { flash_wrong_hy4_right_share: 0.5, flash_always_right_share: 0.3, pass: true },
    }),
  );
}

export interface Lab {
  ctx: Ctx;
  docker: FakeDocker;
  dataDir: string;
  cacheDir: string;
  packageDir: string;
  root: string;
  state: () => unknown;
  call(method: string, route: string, body?: unknown, query?: Record<string, string>): Promise<Response & { body: any }>;
  /** A fresh context over the same state and folders: what a reload of the workbench builds. */
  reload(): Lab;
  setUv(body: string): Promise<string>;
}

export function lab(options: { fetch?: Fetch; root?: string; state?: { value: unknown }; docker?: FakeDocker } = {}): Lab {
  const root = options.root ?? tempDir("lab");
  const dataDir = path.join(root, "data");
  const cacheDir = path.join(root, "cache");
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(cacheDir, { recursive: true });
  const packageDir = fs.existsSync(path.join(root, "package")) ? path.join(root, "package") : fakePackage(root);
  const holder = options.state ?? { value: null as unknown };
  const docker = options.docker ?? new FakeDocker();
  const host = {
    getState: () => holder.value,
    setState: async (next: unknown) => {
      holder.value = structuredClone(next);
    },
    log: () => {},
  };
  const ctx = makeContext({
    host,
    dataDir,
    cacheDir,
    workbenchDir: path.join(root, "workbench"),
    exec: fakeExec(docker),
    ...(options.fetch ? { fetch: options.fetch } : {}),
    uid: 1234,
    gid: 1234,
    // A detached job that would run Docker (the image build) runs this instead: the tests never
    // reach the machine's Docker.
    dockerCommand: fakeDockerCli(root),
  });
  const self: Lab = {
    ctx,
    docker,
    dataDir,
    cacheDir,
    packageDir,
    root,
    state: () => holder.value,
    call: async (method, route, body, query = {}) => (await handle(ctx, { method, path: route, query, body: body ?? null })) as Response & { body: any },
    reload: () => lab({ root, state: holder, docker, ...(options.fetch ? { fetch: options.fetch } : {}) }),
    setUv: async (body) => {
      const uv = fakeUv(root, body);
      await self.call("PUT", "/settings", { uvPath: uv, packageDir });
      return uv;
    },
  };
  return self;
}

/** Polls a job through the API until it is no longer running. */
export async function settle(l: Lab, id: string, timeoutMs = 10_000): Promise<any> {
  const until = Date.now() + timeoutMs;
  for (;;) {
    const res = await l.call("GET", `/jobs/${id}`);
    if (res.body.job.status !== "running") return res.body.job;
    if (Date.now() > until) throw new Error(`job ${id} still running`);
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}
