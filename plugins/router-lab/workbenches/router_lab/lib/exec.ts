/**
 * The one boundary between the handler and the machine: short commands (`docker inspect`,
 * `docker run -d`, `docker stop`), detached job processes, and the liveness of a process. The
 * tests replace this object; nothing else in the handler spawns or signals anything.
 */
import { spawn } from "node:child_process";
import fs from "node:fs";

export interface CommandResult {
  code: number;
  stdout: string;
  stderr: string;
}

export interface Exec {
  /** Runs a short command to completion (at most `timeoutMs`), never through a shell. */
  run(command: string, args: readonly string[], options?: { timeoutMs?: number; env?: Record<string, string> }): Promise<CommandResult>;
  /**
   * Starts `/bin/sh <script>` detached in its own process group, its output already redirected
   * by the script itself, and answers the group leader's pid. It outlives the server.
   */
  spawnDetached(script: string, options: { cwd: string; env: Record<string, string> }): number;
  /** Whether `pid` is alive and is the job started with `marker` on its command line. */
  alive(pid: number, marker: string): boolean;
  /** Signals the process group `pid` leads. */
  killGroup(pid: number, signal: "SIGTERM" | "SIGKILL"): void;
}

export const nodeExec: Exec = {
  run(command, args, options = {}) {
    return new Promise((resolve) => {
      const child = spawn(command, [...args], {
        stdio: ["ignore", "pipe", "pipe"],
        env: options.env ?? (process.env as Record<string, string>),
      });
      let stdout = "";
      let stderr = "";
      const timer = setTimeout(() => child.kill("SIGKILL"), options.timeoutMs ?? 60_000);
      child.stdout.setEncoding("utf8");
      child.stderr.setEncoding("utf8");
      child.stdout.on("data", (chunk: string) => (stdout += chunk));
      child.stderr.on("data", (chunk: string) => (stderr += chunk));
      child.on("error", (error) => {
        clearTimeout(timer);
        resolve({ code: 127, stdout, stderr: stderr + error.message });
      });
      child.on("close", (code) => {
        clearTimeout(timer);
        resolve({ code: code ?? 1, stdout, stderr });
      });
    });
  },

  spawnDetached(script, options) {
    const child = spawn("/bin/sh", [script], {
      cwd: options.cwd,
      env: options.env,
      detached: true,
      stdio: "ignore",
    });
    if (child.pid === undefined) throw new Error(`could not start ${script}`);
    child.unref();
    return child.pid;
  },

  alive(pid, marker) {
    try {
      process.kill(pid, 0);
    } catch {
      return false;
    }
    // A pid is reused once its process is gone: on Linux, make sure it is still our script.
    try {
      const cmdline = fs.readFileSync(`/proc/${pid}/cmdline`, "utf8");
      return cmdline.includes(marker);
    } catch {
      return true;
    }
  },

  killGroup(pid, signal) {
    try {
      process.kill(-pid, signal);
    } catch {
      // already gone
    }
  },
};
