/**
 * The handler's one door to other programs: `nvidia-smi`, `docker` and a detached
 * `llamafactory-cli` process group. Everything goes through `execFile` / `spawn` with an argv
 * array, never a shell line built from input; the one shell the CLI runner starts runs a constant
 * script (./launch-args.ts) with the run's folder as its working directory.
 *
 * Tests hand the job runner a fake of this interface instead (test/fake-machine.ts).
 */
import { execFile, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

export interface ExecResult {
  /** The exit code; 127 when the program is not there, -1 when it timed out or was killed. */
  code: number;
  stdout: string;
  stderr: string;
}

export interface Exec {
  run(cmd: string, args: readonly string[], opts?: { timeoutMs?: number; env?: NodeJS.ProcessEnv }): Promise<ExecResult>;
  /** Starts `cmd` in a process group of its own, detached from the server so it outlives it; answers its pid. */
  spawnDetached(cmd: string, args: readonly string[], opts: { cwd: string; env: NodeJS.ProcessEnv }): number;
  /** Whether a process of group `pgid` is alive. */
  groupAlive(pgid: number): boolean;
  /** Signals the whole group; false when it is gone. */
  signalGroup(pgid: number, signal: "SIGTERM" | "SIGKILL"): boolean;
  /** When process `pid` started, where the platform says (Linux), else null. */
  startToken(pid: number): string | null;
  /** The executable `cmd` on PATH, or null. */
  which(cmd: string): string | null;
}

const MAX_OUTPUT = 4 * 1024 * 1024;

export function nodeExec(): Exec {
  return {
    run(cmd, args, opts = {}) {
      return new Promise((resolve) => {
        execFile(
          cmd,
          [...args],
          { timeout: opts.timeoutMs ?? 30_000, env: opts.env ?? process.env, maxBuffer: MAX_OUTPUT, windowsHide: true },
          (error, stdout, stderr) => {
            const out = String(stdout ?? "");
            const err = String(stderr ?? "");
            if (error === null) return resolve({ code: 0, stdout: out, stderr: err });
            const e = error as NodeJS.ErrnoException & { code?: unknown; killed?: boolean };
            if (e.code === "ENOENT") return resolve({ code: 127, stdout: out, stderr: err });
            resolve({ code: typeof e.code === "number" ? e.code : -1, stdout: out, stderr: err || e.message });
          },
        );
      });
    },
    spawnDetached(cmd, args, opts) {
      const child = spawn(cmd, [...args], { cwd: opts.cwd, env: opts.env, detached: true, stdio: "ignore", windowsHide: true });
      child.on("error", () => undefined);
      child.unref();
      if (child.pid === undefined) throw new Error(`${cmd} could not be started`);
      return child.pid;
    },
    groupAlive(pgid) {
      try {
        process.kill(-pgid, 0);
        return true;
      } catch (error) {
        return (error as NodeJS.ErrnoException).code === "EPERM";
      }
    },
    signalGroup(pgid, signal) {
      try {
        process.kill(-pgid, signal);
        return true;
      } catch {
        return false;
      }
    },
    startToken(pid) {
      try {
        const stat = fs.readFileSync(`/proc/${pid}/stat`, "utf8");
        // Field 22 (starttime) counts from the field after the command, which may hold spaces.
        const fields = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
        return fields[19] ?? null;
      } catch {
        return null;
      }
    },
    which(cmd) {
      for (const dir of (process.env.PATH ?? "").split(path.delimiter)) {
        if (dir === "") continue;
        const file = path.join(dir, cmd);
        try {
          const stat = fs.statSync(file);
          if (stat.isFile()) {
            fs.accessSync(file, fs.constants.X_OK);
            return file;
          }
        } catch {
          // not here
        }
      }
      return null;
    },
  };
}
