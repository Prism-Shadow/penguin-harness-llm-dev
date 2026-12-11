/**
 * The environment check: whether a run can start on this computer, and on what.
 *
 * - The GPUs (nvidia-smi), each with the run of this workbench that holds it.
 * - The runner: `llamafactory-cli` on PATH; otherwise Docker with a LlamaFactory image whose
 *   torch runs on these GPUs. The official image's torch is built for CUDA 12.4 and stops at
 *   sm_90, so GPUs of compute capability 12.x (RTX 50xx, Blackwell) need an image whose torch is
 *   built for CUDA 12.8 or newer — the one the Skill's Dockerfile builds. Each image is asked
 *   once, in the background (`python -c "import torch …"` in a throwaway container, no GPU
 *   needed), and the answer kept by image id.
 * - The model hub: Hugging Face, a mirror the server's HF_ENDPOINT names, or ModelScope
 *   (USE_MODELSCOPE_HUB), and whether it answers. The values of those variables are never read
 *   out, logged or answered — only whether they are set.
 */
import type { Exec } from "./exec.js";
import type { DockerImage, Gpu, Machine } from "./machine.js";
import type { ImageProbe, StateStore } from "./state.js";
import type { EnvMissing, EnvReport, GpuInfo } from "./types.js";

const TORCH_PROBE = "import torch; print(torch.__version__, torch.version.cuda)";
/** An image whose probe failed is asked again after this long. */
const RETRY_FAILED_PROBE_MS = 60 * 60 * 1000;
const HUB_TTL_MS = 60_000;

export type RunnerChoice = { ok: true; runner: "cli"; image: null; backend?: "npu" } | { ok: true; runner: "docker"; image: DockerImage } | { ok: false; missing: EnvMissing };

/** Whether `cuda` ("12.8", "13.0") is at least major.minor. */
export function cudaAtLeast(cuda: string, major: number, minor: number): boolean {
  const [a = 0, b = 0] = cuda.split(".").map((x) => Number.parseInt(x, 10));
  return a > major || (a === major && b >= minor);
}

export function needsCu128(gpus: readonly Gpu[]): boolean {
  return gpus.some((g) => g.computeCapability !== null && Number.parseFloat(g.computeCapability) >= 12);
}

/** Whether an image's torch runs on these GPUs; torch 2.9 is refused by LlamaFactory for Qwen3.5. */
export function imageUsable(probe: ImageProbe, cu128: boolean): boolean {
  if (probe.cuda === null || probe.torch === null) return false;
  if (probe.torch.startsWith("2.9.")) return false;
  return !cu128 || cudaAtLeast(probe.cuda, 12, 8);
}

export interface EnvironmentDeps {
  exec: Exec;
  machine: Machine;
  store: StateStore;
  env: NodeJS.ProcessEnv;
  now: () => number;
  /** Whether a URL answers at all within a few seconds. */
  probeUrl: (url: string) => Promise<boolean>;
}

export class Environment {
  private readonly probing = new Map<string, Promise<void>>();
  private hub: { at: number; reachable: boolean | null } | null = null;

  constructor(private readonly d: EnvironmentDeps) {}

  /** The probes still in flight, for tests and shutdown. */
  settled(): Promise<void> {
    return Promise.all([...this.probing.values()]).then(() => undefined);
  }

  /** How a run would start now, or what is missing. Starts probing images it has not asked yet. */
  async choose(): Promise<RunnerChoice> {
    const gpus = await this.d.machine.gpus();
    if (gpus === null || gpus.length === 0) return { ok: false, missing: "no_gpu" };
    if (gpus.some((g) => g.backend === "npu")) {
      return this.d.machine.cli() !== null ? { ok: true, runner: "cli", image: null, backend: "npu" } : { ok: false, missing: "no_runner" };
    }
    if (this.d.machine.cli() !== null) return { ok: true, runner: "cli", image: null };
    if ((await this.d.machine.docker()) === null) return { ok: false, missing: "no_runner" };
    const images = await this.d.machine.images();
    const cu128 = needsCu128(gpus);
    const probes = this.d.store.read().images;
    let unknown = false;
    const usable: DockerImage[] = [];
    for (const image of images) {
      const probe = probes[image.id];
      if (probe === undefined || this.stale(probe)) {
        this.probe(image);
        unknown = true;
        continue;
      }
      if (imageUsable(probe, cu128)) usable.push(image);
    }
    if (usable.length > 0) {
      usable.sort((a, b) => b.createdAt.localeCompare(a.createdAt) || a.ref.localeCompare(b.ref));
      return { ok: true, runner: "docker", image: usable[0]! };
    }
    return { ok: false, missing: unknown ? "checking_image" : "no_image" };
  }

  /** The whole report `GET /env` answers. `holders` maps a GPU index to the run that holds it. */
  async report(holders: ReadonlyMap<number, string>): Promise<EnvReport> {
    const [gpus, choice] = await Promise.all([this.d.machine.gpus(), this.choose()]);
    const docker = (await this.d.machine.docker()) !== null;
    const images = docker ? await this.d.machine.images() : [];
    const probes = this.d.store.read().images;
    const cu128 = gpus !== null && needsCu128(gpus);
    const gpuInfo: GpuInfo[] = (gpus ?? []).map((g) => {
      const run = holders.get(g.index) ?? null;
      return {
        index: g.index,
        ...(g.backend ? { backend: g.backend, physicalIndex: g.physicalIndex } : {}),
        name: g.name,
        memoryUsedMiB: g.memoryUsedMiB,
        memoryTotalMiB: g.memoryTotalMiB,
        computeCapability: g.computeCapability,
        run,
        external: run === null && g.processes > 0,
      };
    });
    const chosen = choice.ok && choice.runner === "docker" ? choice.image : null;
    const chosenProbe = chosen === null ? undefined : probes[chosen.id];
    return {
      ready: choice.ok,
      missing: choice.ok ? null : choice.missing,
      runner: choice.ok ? choice.runner : null,
      cli: this.d.machine.cli() !== null,
      docker,
      image: chosen === null ? null : { name: chosen.ref, torch: chosenProbe?.torch ?? null, cuda: chosenProbe?.cuda ?? null },
      images: images.map((image) => {
        const probe = probes[image.id];
        return { name: image.ref, usable: gpus?.some((g) => g.backend === "npu") ? false : probe === undefined ? null : imageUsable(probe, cu128) };
      }),
      needsCu128: cu128,
      gpus: gpuInfo,
      hub: { kind: this.hubKind(), reachable: await this.hubReachable() },
      cache: this.hfHome() !== null ? "hf_home" : "shared",
      builtinDatasets: choice.ok && choice.runner === "docker",
    };
  }

  /** The server's HF_HOME when it names an absolute folder; runs then share the user's own model cache. */
  hfHome(): string | null {
    const v = this.d.env.HF_HOME;
    return typeof v === "string" && v.startsWith("/") ? v : null;
  }

  private hubKind(): EnvReport["hub"]["kind"] {
    const ms = this.d.env.USE_MODELSCOPE_HUB;
    if (ms !== undefined && ms !== "" && ms !== "0" && ms.toLowerCase() !== "false") return "modelscope";
    return this.d.env.HF_ENDPOINT ? "mirror" : "huggingface";
  }

  private async hubReachable(): Promise<boolean | null> {
    const now = this.d.now();
    if (this.hub !== null && now - this.hub.at < HUB_TTL_MS) return this.hub.reachable;
    const kind = this.hubKind();
    const endpoint = kind === "modelscope" ? "https://www.modelscope.cn" : kind === "mirror" ? this.d.env.HF_ENDPOINT! : "https://huggingface.co";
    let reachable: boolean | null;
    try {
      reachable = /^https?:\/\//.test(endpoint) ? await this.d.probeUrl(endpoint) : false;
    } catch {
      reachable = null;
    }
    this.hub = { at: now, reachable };
    return reachable;
  }

  private stale(probe: ImageProbe): boolean {
    return probe.cuda === null && this.d.now() - Date.parse(probe.checkedAt) > RETRY_FAILED_PROBE_MS;
  }

  private probe(image: DockerImage): void {
    if (this.probing.has(image.id)) return;
    const task = (async () => {
      const r = await this.d.exec.run("docker", ["run", "--rm", "--entrypoint", "python", image.id, "-c", TORCH_PROBE], { timeoutMs: 180_000 });
      const last = r.code === 0 ? (r.stdout.trim().split("\n").pop() ?? "") : "";
      const [torch = null, cuda = null] = last.split(/\s+/);
      const probe: ImageProbe = {
        torch: torch && /^\d/.test(torch) ? torch : null,
        cuda: cuda && /^\d+\.\d+/.test(cuda) ? cuda : null,
        checkedAt: new Date(this.d.now()).toISOString(),
      };
      await this.d.store.update((s) => {
        s.images[image.id] = probe;
      });
    })()
      .catch(() => undefined)
      .finally(() => this.probing.delete(image.id));
    this.probing.set(image.id, task);
  }
}
