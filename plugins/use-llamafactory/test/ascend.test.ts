import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { parseAscendDevices as parseSkillDevices } from "../skills/use-llamafactory/scripts/ascend.mjs";
import { parseAscendDevices } from "../workbenches/llamaboard/lib/ascend.js";
import { FakeMachine } from "./fake-machine.js";
import { FORM_YAML, Studio, tempDir } from "./helpers.js";

const info = [
  "| NPU Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |",
  "| Chip | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |",
  "| 3 910B3 | OK | 94.5 45 0 / 0 |",
  "| 0 | 0000:82:00.0 | 0 0 / 0 3239 / 65536 |",
  "| 6 910B3 | OK | 95 45 0 / 0 |",
  "| 0 | 0000:84:00.0 | 0 0 / 0 4096 / 65536 |",
  "| NPU Chip | Process id | Process name | Process memory(MB) | Process id in container |",
  "| 6 0 | 12345 | python | 1000 | 12 |",
].join("\n");
const mapping = "NPU ID    Chip ID    Chip Logic ID    Chip Name\n3         0          0                Ascend 910B3\n6         0          1                Ascend 910B3";
class AscendMachine extends FakeMachine {
  constructor(cli: string | null = "/usr/local/bin/llamafactory-cli") {
    super({ gpus: [], cli });
  }
  override async run(cmd: string, args: readonly string[], opts: { env?: NodeJS.ProcessEnv } = {}) {
    if (cmd === "npu-smi") {
      this.calls.push({ cmd, args: [...args] });
      return { code: 0, stdout: args.includes("-m") ? mapping : info, stderr: "" };
    }
    return super.run(cmd, args, opts);
  }
}

describe("Ascend NPU local runner", () => {
  it("maps card/chip IDs to runtime IDs, reports HBM and busy processes, respects the mask", () => {
    expect(parseAscendDevices(info, mapping)).toEqual(parseSkillDevices(info, mapping));
    expect(parseAscendDevices(info, mapping)).toMatchObject([
      { index: 0, name: "Ascend 910B3", backend: "npu", memoryUsedMiB: 3239, memoryTotalMiB: 65536, processes: 0 },
      { index: 1, backend: "npu", processes: 1 },
    ]);
    expect(parseAscendDevices(info, mapping, "1").map((g) => g.index)).toEqual([1]);
    expect(parseAscendDevices(info, mapping, "").length).toBe(0);
    expect(parseAscendDevices(info, "")).toEqual([]);
    expect(parseAscendDevices(info.replace("3 910B3 | OK", "3 910B3 | Fault"), mapping).map((g) => g.index)).toEqual([1]);
  });

  it("reads A3 Chip and Phy-ID in one cell, including two dies on the same board", () => {
    const a3 = [
      "| NPU Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |",
      "| Chip Phy-ID | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |",
      "| 0 910C | OK | 157.3 32 0 / 0 |",
      "| 0 0 | 0000:9D:00.0 | 0 0 / 0 3130 / 65536 |",
      "| 0 910C | OK | - 32 0 / 0 |",
      "| 1 0 | 0000:9D:00.0 | 0 0 / 0 5050 / 65536 |",
    ].join("\n");
    const ids = "NPU ID    Chip ID    Chip Logic ID\n0         0          4\n0         1          7";
    for (const parse of [parseAscendDevices, parseSkillDevices]) {
      expect(parse(a3, ids)).toMatchObject([
        { index: 4, physicalIndex: 0, memoryUsedMiB: 3130 },
        { index: 7, physicalIndex: 0, memoryUsedMiB: 5050 },
      ]);
      expect(parse(a3, ids, "7").map((g) => g.index)).toEqual([7]);
    }
  });

  it("reports the same logical NPU IDs through the standalone Skill helper", () => {
    const bin = tempDir();
    const executable = (name: string, body: string) => fs.writeFileSync(path.join(bin, name), "#!/bin/sh\n" + body, { mode: 0o755 });
    executable("nvidia-smi", "exit 127\n");
    executable("docker", "exit 127\n");
    executable("llamafactory-cli", "echo 0.9.5\n");
    executable("npu-smi", `if [ "$2" = "-m" ]; then\ncat <<'MAP'\n${mapping}\nMAP\nelse\ncat <<'INFO'\n${info}\nINFO\nfi\n`);
    const helper = fileURLToPath(new URL("../skills/use-llamafactory/scripts/lf.mjs", import.meta.url));
    const result = JSON.parse(execFileSync(process.execPath, [helper, "check"], {
      encoding: "utf8", env: { PATH: bin + ":/usr/bin:/bin", ASCEND_RT_VISIBLE_DEVICES: "1" },
    }));
    expect(result.gpus).toMatchObject([{ index: 1, backend: "npu" }]);
    expect(result.needsCu128Image).toBe(false);
  });

  it("starts CLI training with the selected NPU and never uses CUDA Docker", async () => {
    const st = await new Studio({ machine: new AscendMachine(), env: { ASCEND_RT_VISIBLE_DEVICES: "0,1", CUDA_VISIBLE_DEVICES: "5", PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True" } }).ready();
    expect((await st.get("/env")).body).toMatchObject({ ready: true, runner: "cli", needsCu128: false, gpus: [{ index: 0, backend: "npu", external: false }, { index: 1, backend: "npu", external: true }] });
    fs.writeFileSync(path.join(st.datasetsDir, "mine.json"), JSON.stringify([{ instruction: "q", input: "", output: "a" }]));
    const yaml = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: mine");
    expect((await st.launch("npu-run", [0], yaml)).status).toBe(201);
    const spawn = st.machine.calls.find((c) => c.cmd === "sh")!;
    expect(spawn.env?.ASCEND_RT_VISIBLE_DEVICES).toBe("0");
    expect(spawn.env?.CUDA_VISIBLE_DEVICES).toBeUndefined();
    expect(spawn.env?.PYTORCH_CUDA_ALLOC_CONF).toBeUndefined();
    expect(st.machine.dockerRuns()).toEqual([]);
    expect((await st.launch("busy-npu", [1], yaml)).body.run.status).toBe("queued");
  });

  it("accepts only the physical alias of the sole visible NPU", async () => {
    const st = await new Studio({ machine: new AscendMachine(), env: { ASCEND_RT_VISIBLE_DEVICES: "0" } }).ready();
    fs.writeFileSync(path.join(st.datasetsDir, "mine.json"), JSON.stringify([{ instruction: "q", input: "", output: "a" }]));
    const yaml = FORM_YAML.replace("dataset_dir: <builtin>", "dataset_dir: <datasets>").replace("dataset: alpaca_en_demo", "dataset: mine");
    expect((await st.launch("bad-index", [9], yaml)).status).toBe(400);
    expect((await st.launch("physical-alias", [3], yaml)).status).toBe(201);
    expect(st.machine.calls.find((c) => c.cmd === "sh")?.env?.ASCEND_RT_VISIBLE_DEVICES).toBe("0");
  });

  it("does not fall back to a CUDA image on an NPU machine without the CLI", async () => {
    const st = await new Studio({ machine: new AscendMachine(null) }).ready();
    expect((await st.get("/env")).body).toMatchObject({ ready: false, missing: "no_runner", runner: null });
    expect(st.machine.dockerRuns()).toEqual([]);
    expect(st.machine.calls.some((c) => c.cmd === "docker" && c.args[0] === "run")).toBe(false);
  });
});
