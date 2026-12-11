/**
 * What this computer has, read through ./exec.ts and kept for a few seconds so a page polling the
 * task list does not run nvidia-smi and docker on every request: the GPUs and what computes on
 * them, Docker and its LlamaFactory images, the containers that carry the workbench's run label,
 * and `llamafactory-cli` on PATH.
 */
import type { Exec } from "./exec.js";

/** The Docker label every container of a run carries: the run's folder, absolute. */
export const RUN_LABEL = "penguin.llamafactory.run";

export interface Gpu {
  index: number;
  uuid: string;
  name: string;
  computeCapability: string | null;
  memoryUsedMiB: number;
  memoryTotalMiB: number;
  /** Processes computing on it, any of them. */
  processes: number;
}

export interface DockerImage {
  ref: string;
  id: string;
  createdAt: string;
}

export interface LabelledContainer {
  name: string;
  /** The run folder its label names. */
  runDir: string;
}

const TTL_MS = 2500;

class Cached<T> {
  private value: { at: number; v: Promise<T> } | null = null;
  constructor(
    private readonly load: () => Promise<T>,
    private readonly now: () => number,
    private readonly ttl = TTL_MS,
  ) {}
  get(fresh = false): Promise<T> {
    const t = this.now();
    if (!fresh && this.value !== null && t - this.value.at < this.ttl) return this.value.v;
    const v = this.load();
    this.value = { at: t, v };
    return v;
  }
  clear(): void {
    this.value = null;
  }
}

const num = (s: string | undefined): number => {
  const n = Number.parseFloat(s ?? "");
  return Number.isFinite(n) ? n : 0;
};

export class Machine {
  private readonly gpuList: Cached<Gpu[] | null>;
  private readonly dockerVersion: Cached<string | null>;
  private readonly imageList: Cached<DockerImage[]>;
  private readonly labelled: Cached<LabelledContainer[] | null>;

  constructor(
    private readonly exec: Exec,
    now: () => number = Date.now,
  ) {
    this.gpuList = new Cached(() => this.readGpus(), now);
    this.dockerVersion = new Cached(() => this.readDockerVersion(), now, 30_000);
    this.imageList = new Cached(() => this.readImages(), now, 10_000);
    this.labelled = new Cached(() => this.readLabelled(), now);
  }

  /** The GPUs, or null when there is no nvidia-smi (or it fails). */
  gpus(fresh = false): Promise<Gpu[] | null> {
    return this.gpuList.get(fresh);
  }

  /** The Docker server's version, or null when Docker is not usable. */
  docker(): Promise<string | null> {
    return this.dockerVersion.get();
  }

  /** Local images whose name says LlamaFactory. */
  images(fresh = false): Promise<DockerImage[]> {
    return this.imageList.get(fresh);
  }

  /** Running containers carrying the run label; null when Docker could not be asked. */
  containers(fresh = false): Promise<LabelledContainer[] | null> {
    return this.labelled.get(fresh);
  }

  cli(): string | null {
    return this.exec.which("llamafactory-cli");
  }

  /** Forgets what it read, after the workbench itself started or stopped something. */
  invalidate(): void {
    this.gpuList.clear();
    this.labelled.clear();
    this.imageList.clear();
  }

  private async readGpus(): Promise<Gpu[] | null> {
    let r = await this.exec.run("nvidia-smi", ["--query-gpu=index,uuid,name,compute_cap,memory.used,memory.total", "--format=csv,noheader,nounits"]);
    let hasCap = true;
    if (r.code !== 0 && r.code !== 127) {
      // An older driver has no compute_cap field.
      r = await this.exec.run("nvidia-smi", ["--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"]);
      hasCap = false;
    }
    if (r.code !== 0) return this.readNpus();
    const gpus: Gpu[] = [];
    for (const row of r.stdout.split("\n")) {
      if (row.trim() === "") continue;
      const f = row.split(",").map((x) => x.trim());
      const index = Number.parseInt(f[0] ?? "", 10);
      if (!Number.isInteger(index)) continue;
      const [uuid = "", name = "GPU"] = [f[1], f[2]];
      const cap = hasCap ? (f[3] ?? null) : null;
      const used = hasCap ? f[4] : f[3];
      const total = hasCap ? f[5] : f[4];
      gpus.push({
        index,
        uuid,
        name,
        computeCapability: cap !== null && /^\d+(\.\d+)?$/.test(cap) ? cap : null,
        memoryUsedMiB: num(used),
        memoryTotalMiB: num(total),
        processes: 0,
      });
    }
    const apps = await this.exec.run("nvidia-smi", ["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]);
    if (apps.code === 0) {
      for (const row of apps.stdout.split("\n")) {
        const uuid = row.split(",")[0]?.trim();
        const gpu = gpus.find((g) => g.uuid !== "" && g.uuid === uuid);
        if (gpu) gpu.processes++;
      }
    }
    return gpus;
  }

  private async readNpus(): Promise<Gpu[] | null> {
    const r = await this.exec.run("npu-smi", ["info"]);
    if (r.code !== 0) return null;
    const gpus: Gpu[] = [];
    for (const line of r.stdout.split("\n")) {
      if (!line.trim().startsWith("|")) continue;
      const cells = line.split("|").slice(1, -1).map((c) => c.trim());
      if (cells.length === 3) {
        const c0 = cells[0] ?? "";
        if (/^(?:NPU|Chip)\b/i.test(c0)) continue;
        const dev = /^(\d+)\s+(\S.*)$/.exec(c0);
        if (dev && !/^\d+$/.test(dev[2]!)) {
          const raw = dev[2]!.trim();
          gpus.push({
            index: gpus.length,
            uuid: `NPU-${dev[1]!}`,
            name: /^ascend\b/i.test(raw) ? raw : `Ascend ${raw}`,
            computeCapability: null,
            memoryUsedMiB: 0,
            memoryTotalMiB: 0,
            processes: 0,
          });
        } else if (/^\d+$/.test(c0) && gpus.length > 0) {
          const last = gpus[gpus.length - 1]!;
          if (last.memoryTotalMiB === 0) {
            const pairs = [...(cells[2] ?? "").matchAll(/(\d+)\s*\/\s*(\d+)/g)];
            const mem = [...pairs].reverse().find((m) => num(m[2]) > 0) ?? pairs[pairs.length - 1];
            if (mem) {
              last.memoryUsedMiB = num(mem[1]);
              last.memoryTotalMiB = num(mem[2]);
            }
          }
        }
      } else if (cells.length === 4) {
        const proc = /^(\d+)\s+\d+$/.exec(cells[0] ?? "");
        if (proc && /^\d+$/.test(cells[1] ?? "")) {
          const gpu = gpus.find((g) => g.uuid === `NPU-${proc[1]!}`);
          if (gpu) gpu.processes++;
        }
      }
    }
    return gpus.length > 0 ? gpus : null;
  }

  private async readDockerVersion(): Promise<string | null> {
    const r = await this.exec.run("docker", ["version", "--format", "{{.Server.Version}}"], { timeoutMs: 15_000 });
    const v = r.stdout.trim();
    return r.code === 0 && v !== "" ? v : null;
  }

  private async readImages(): Promise<DockerImage[]> {
    if ((await this.docker()) === null) return [];
    const r = await this.exec.run("docker", ["images", "--format", "{{.Repository}}:{{.Tag}}\t{{.ID}}\t{{.CreatedAt}}"], { timeoutMs: 20_000 });
    if (r.code !== 0) return [];
    const out: DockerImage[] = [];
    for (const row of r.stdout.split("\n")) {
      const [ref = "", id = "", createdAt = ""] = row.split("\t");
      if (!/llama-?factory/i.test(ref) || ref.includes("<none>") || id === "") continue;
      out.push({ ref, id, createdAt });
    }
    return out;
  }

  private async readLabelled(): Promise<LabelledContainer[] | null> {
    if ((await this.docker()) === null) return null;
    const r = await this.exec.run(
      "docker",
      ["ps", "--filter", `label=${RUN_LABEL}`, "--format", `{{.Names}}\t{{.Label "${RUN_LABEL}"}}`],
      { timeoutMs: 15_000 },
    );
    if (r.code !== 0) return null;
    const out: LabelledContainer[] = [];
    for (const row of r.stdout.split("\n")) {
      const [name = "", runDir = ""] = row.split("\t");
      if (name !== "" && runDir !== "") out.push({ name, runDir });
    }
    return out;
  }
}
