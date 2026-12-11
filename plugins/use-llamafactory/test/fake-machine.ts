/**
 * The one fake at the process boundary (lib/exec.ts): a computer with NVIDIA GPUs, Docker and its
 * images, and optionally `llamafactory-cli`, answering exactly the commands the handler runs.
 *
 * A container started with `docker run -d` keeps running until the test ends it (`finish`),
 * which appends the exit marker to the run's log the way the real script does; a CLI run is a
 * process group that lives until `finishPid` or a signal. Every command is recorded.
 */
import fs from "node:fs";
import path from "node:path";
import type { Exec, ExecResult } from "../workbenches/llamaboard/lib/exec.js";

export interface FakeGpu {
  index: number;
  name?: string;
  computeCapability?: string;
  memoryTotalMiB?: number;
  /** Processes the workbench did not start, computing on it. */
  external?: number;
}

export interface FakeImage {
  ref: string;
  id: string;
  createdAt?: string;
  torch: string;
  cuda: string;
}

interface Container {
  name: string;
  runDir: string;
  gpus: number[];
  args: string[];
}

interface Proc {
  pid: number;
  cwd: string;
  env: NodeJS.ProcessEnv;
  alive: boolean;
  token: string;
}

const ok = (stdout = ""): ExecResult => ({ code: 0, stdout, stderr: "" });

export class FakeMachine implements Exec {
  gpus: FakeGpu[];
  images: FakeImage[];
  docker: boolean;
  cli: string | null;
  npuSmi: string | null;
  /** Make the next `docker run -d` fail with this stderr. */
  failNextRun: string | null = null;
  readonly calls: { cmd: string; args: string[]; env?: NodeJS.ProcessEnv }[] = [];
  readonly containers = new Map<string, Container>();
  readonly procs = new Map<number, Proc>();
  readonly signals: { pid: number; signal: string }[] = [];
  private nextPid = 4000;

  constructor(o: { gpus?: FakeGpu[]; images?: FakeImage[]; docker?: boolean; cli?: string | null; npuSmi?: string | null } = {}) {
    this.gpus = o.gpus ?? [
      { index: 0, name: "NVIDIA GeForce RTX 5090", computeCapability: "12.0" },
      { index: 1, name: "NVIDIA GeForce RTX 5090", computeCapability: "12.0" },
    ];
    this.images = o.images ?? [
      { ref: "hiyouga/llamafactory:latest", id: "sha-official", createdAt: "2026-11-28 08:00:00 +0800 CST", torch: "2.6.0+cu124", cuda: "12.4" },
      { ref: "llamafactory:cu128", id: "sha-cu128", createdAt: "2026-11-28 09:00:00 +0800 CST", torch: "2.10.0+cu128", cuda: "12.8" },
    ];
    this.docker = o.docker ?? true;
    this.cli = o.cli ?? null;
    this.npuSmi = o.npuSmi ?? null;
  }

  /** The `docker run -d` calls, each as its argv. */
  dockerRuns(): string[][] {
    return this.calls.filter((c) => c.cmd === "docker" && c.args[0] === "run" && c.args[1] === "-d").map((c) => c.args);
  }

  /** Ends a container as the run script would: the exit marker, then the container is gone. */
  finish(name: string, code = 0): void {
    const c = this.containers.get(name);
    if (!c) throw new Error(`no container ${name}`);
    fs.appendFileSync(path.join(c.runDir, "running_log.txt"), `llamafactory-cli exited with status ${code}\n`);
    this.containers.delete(name);
  }

  /** The container a run is in. */
  containerOf(runDir: string): Container | undefined {
    return [...this.containers.values()].find((c) => c.runDir === runDir);
  }

  /** Ends a CLI run's process group as the run script would. */
  finishPid(pid: number, code = 0): void {
    const p = this.procs.get(pid);
    if (!p?.alive) throw new Error(`no live process ${pid}`);
    fs.appendFileSync(path.join(p.cwd, "running_log.txt"), `llamafactory-cli exited with status ${code}\n`);
    p.alive = false;
  }

  async run(cmd: string, args: readonly string[], opts: { env?: NodeJS.ProcessEnv } = {}): Promise<ExecResult> {
    const a = [...args];
    this.calls.push({ cmd, args: a, env: opts.env });
    if (cmd === "nvidia-smi") {
      if (this.gpus.length === 0) return { code: 127, stdout: "", stderr: "" };
      if (a[0]?.startsWith("--query-gpu")) {
        return ok(
          this.gpus
            .map((g) => `${g.index}, GPU-${g.index}, ${g.name ?? "NVIDIA GeForce RTX 5090"}, ${g.computeCapability ?? "12.0"}, ${this.used(g)}, ${g.memoryTotalMiB ?? 32607}`)
            .join("\n"),
        );
      }
      if (a[0]?.startsWith("--query-compute-apps")) {
        const rows: string[] = [];
        for (const g of this.gpus) for (let i = 0; i < (g.external ?? 0); i++) rows.push(`GPU-${g.index}, ${9000 + i}`);
        return ok(rows.join("\n"));
      }
    }
    if (cmd === "npu-smi" && this.npuSmi !== null) return ok(this.npuSmi);
    if (cmd === "docker") {
      if (!this.docker) return { code: 127, stdout: "", stderr: "" };
      switch (a[0]) {
        case "version":
          return ok("27.3.1\n");
        case "images":
          return ok(this.images.map((i) => `${i.ref}\t${i.id}\t${i.createdAt ?? ""}`).join("\n"));
        case "ps":
          return ok([...this.containers.values()].map((c) => `${c.name}\t${c.runDir}`).join("\n"));
        case "stop": {
          const name = a[a.length - 1]!;
          this.containers.delete(name);
          return ok(`${name}\n`);
        }
        case "run": {
          if (a.includes("--entrypoint")) {
            const image = this.images.find((i) => a.includes(i.id));
            return image ? ok(`${image.torch} ${image.cuda}\n`) : { code: 125, stdout: "", stderr: "no such image" };
          }
          if (a[1] === "-d") {
            if (this.failNextRun !== null) {
              const stderr = this.failNextRun;
              this.failNextRun = null;
              return { code: 125, stdout: "", stderr };
            }
            const name = a[a.indexOf("--name") + 1]!;
            const label = a[a.indexOf("--label") + 1]!;
            const gpuArg = a[a.indexOf("--gpus") + 1]!.replace(/"/g, "").replace("device=", "");
            this.containers.set(name, { name, runDir: label.slice(label.indexOf("=") + 1), gpus: gpuArg.split(",").map(Number), args: a });
            return ok("0123456789abcdef\n");
          }
        }
      }
    }
    return { code: 127, stdout: "", stderr: `${cmd}: not found` };
  }

  /** Memory in use: a little, plus a lot for each run on it. */
  private used(g: FakeGpu): number {
    const runs = [...this.containers.values()].filter((c) => c.gpus.includes(g.index)).length;
    return 17 + runs * 9000 + (g.external ?? 0) * 2000;
  }

  spawnDetached(cmd: string, args: readonly string[], opts: { cwd: string; env: NodeJS.ProcessEnv }): number {
    this.calls.push({ cmd, args: [...args], env: opts.env });
    const pid = this.nextPid++;
    this.procs.set(pid, { pid, cwd: opts.cwd, env: opts.env, alive: true, token: `t${pid}` });
    return pid;
  }

  groupAlive(pgid: number): boolean {
    return this.procs.get(pgid)?.alive ?? false;
  }

  signalGroup(pgid: number, signal: "SIGTERM" | "SIGKILL"): boolean {
    this.signals.push({ pid: pgid, signal });
    const p = this.procs.get(pgid);
    if (!p?.alive) return false;
    p.alive = false;
    return true;
  }

  startToken(pid: number): string | null {
    return this.procs.get(pid)?.token ?? null;
  }

  which(cmd: string): string | null {
    return cmd === "llamafactory-cli" ? this.cli : null;
  }
}
