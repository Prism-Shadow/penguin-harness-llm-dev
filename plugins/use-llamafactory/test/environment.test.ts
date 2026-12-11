/**
 * The environment check behind the launch page's status line.
 *
 * Given a computer with or without NVIDIA GPUs, Docker, LlamaFactory images or the CLI,
 * when the page asks whether a run can start,
 * then it hears which runner and image runs would use — on Blackwell GPUs only an image whose
 * torch is built for CUDA 12.8 or newer, never torch 2.9 — or the one thing missing, and a launch
 * is refused until that is fixed.
 */
import { describe, expect, it } from "vitest";
import { FakeMachine } from "./fake-machine.js";
import { FORM_YAML, Studio } from "./helpers.js";

describe("the environment check", () => {
  it("says it is checking the images first, then picks the CUDA 12.8 image for RTX 5090s and reports the GPUs", async () => {
    const st = new Studio();
    expect((await st.get("/env")).body).toMatchObject({ ready: false, missing: "checking_image" });
    await st.ready();
    const env = (await st.get("/env")).body;
    expect(env).toMatchObject({
      ready: true,
      runner: "docker",
      image: { name: "llamafactory:cu128", torch: "2.10.0+cu128", cuda: "12.8" },
      needsCu128: true,
      builtinDatasets: true,
      cache: "hf_home",
      hub: { kind: "huggingface", reachable: true },
    });
    expect(env.images).toEqual([
      { name: "hiyouga/llamafactory:latest", usable: false },
      { name: "llamafactory:cu128", usable: true },
    ]);
    expect(env.gpus).toEqual([
      { index: 0, name: "NVIDIA GeForce RTX 5090", memoryUsedMiB: 17, memoryTotalMiB: 32607, computeCapability: "12.0", run: null, external: false },
      { index: 1, name: "NVIDIA GeForce RTX 5090", memoryUsedMiB: 17, memoryTotalMiB: 32607, computeCapability: "12.0", run: null, external: false },
    ]);
  });

  it("takes the official image on GPUs it supports, and refuses torch 2.9", async () => {
    const older = new FakeMachine({
      gpus: [{ index: 0, name: "NVIDIA A100", computeCapability: "8.0" }],
      images: [
        { ref: "hiyouga/llamafactory:latest", id: "sha-official", torch: "2.6.0+cu124", cuda: "12.4" },
        { ref: "llamafactory:torch29", id: "sha-29", createdAt: "2026-12-01", torch: "2.9.1+cu128", cuda: "12.8" },
      ],
    });
    const env = (await (await new Studio({ machine: older }).ready()).get("/env")).body;
    expect(env).toMatchObject({ ready: true, image: { name: "hiyouga/llamafactory:latest" }, needsCu128: false });
  });

  it("names what is missing, and refuses a launch until it is there", async () => {
    const noImage = await new Studio({ machine: new FakeMachine({ images: [{ ref: "hiyouga/llamafactory:latest", id: "x", torch: "2.6.0+cu124", cuda: "12.4" }] }) }).ready();
    expect((await noImage.get("/env")).body).toMatchObject({ ready: false, missing: "no_image" });
    expect((await noImage.launch("waits", [0])).body.problems).toContainEqual({ code: "not_ready", value: "no_image" });

    const noDocker = await new Studio({ machine: new FakeMachine({ docker: false }) }).ready();
    expect((await noDocker.get("/env")).body).toMatchObject({ ready: false, missing: "no_runner", docker: false });

    const noGpu = await new Studio({ machine: new FakeMachine({ gpus: [] }) }).ready();
    expect((await noGpu.get("/env")).body).toMatchObject({ ready: false, missing: "no_gpu", gpus: [] });
  });

  it("runs with llamafactory-cli when it is on PATH, without LlamaFactory's demo data", async () => {
    const st = await new Studio({ machine: new FakeMachine({ cli: "/usr/local/bin/llamafactory-cli", docker: false }) }).ready();
    expect((await st.get("/env")).body).toMatchObject({ ready: true, runner: "cli", cli: true, builtinDatasets: false, image: null });
    expect((await st.get("/datasets")).body.builtin).toEqual([]);
  });

  it("does not flag the demo data while the images are still being checked, and starts the run once they are", async () => {
    const st = new Studio();
    const codes = async (): Promise<string[]> =>
      ((await st.post("/config/check", { yaml: FORM_YAML, name: "first", gpus: [0] })).body.problems as { code: string }[]).map((p) => p.code);
    expect(await codes()).not.toContain("builtin_needs_docker");

    await st.ready();
    expect(await codes()).toEqual([]);
    expect((await st.launch("first", [0])).status).toBe(201);
  });

  it("tells a mirror or ModelScope from Hugging Face without ever answering the variable's value", async () => {
    const mirror = await new Studio({ env: { HF_ENDPOINT: "https://mirror.example" } }).ready();
    const body = (await mirror.get("/env")).body;
    expect(body.hub).toEqual({ kind: "mirror", reachable: true });
    expect(JSON.stringify(body)).not.toContain("mirror.example");
    expect(body.cache).toBe("shared");
    const ms = await new Studio({ env: { USE_MODELSCOPE_HUB: "1" } }).ready();
    expect((await ms.get("/env")).body.hub.kind).toBe("modelscope");
  });

  it("falls back to npu-smi on Ascend NPUs when nvidia-smi is absent", async () => {
    const npuSmi = [
      "+---------------------------+---------------+----------------------------------------------------+",
      "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
      "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
      "+===========================+===============+====================================================+",
      "| 5     910B3               | OK            | 95.3        48                0    / 0             |",
      "| 0                         | 0000:02:00.0  | 0           0    / 0          3460 / 65536         |",
      "+===========================+===============+====================================================+",
      "| No running processes found in NPU 5                                                            |",
      "+===========================+===============+====================================================+",
    ].join("\n");
    const st = await new Studio({ machine: new FakeMachine({ gpus: [], npuSmi, cli: "/usr/local/bin/llamafactory-cli", docker: false }) }).ready();
    const env = (await st.get("/env")).body;
    expect(env).toMatchObject({
      ready: true,
      runner: "cli",
      gpus: [{ index: 0, name: "Ascend 910B3", memoryUsedMiB: 3460, memoryTotalMiB: 65536, computeCapability: null, run: null, external: false }],
    });
  });
});
