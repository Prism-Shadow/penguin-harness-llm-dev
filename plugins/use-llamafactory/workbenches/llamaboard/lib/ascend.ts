// npu-smi's card/chip IDs can differ from the runtime's logical device IDs,
// especially in containers. Only expose chips with an explicit logical mapping.
import type { Gpu } from "./machine.js";

export function parseAscendDevices(info: string, mapping: string, visible?: string): Gpu[] {
  const lines = mapping.replaceAll("Chip Logic-ID", "Chip Logic ID").split(/\r?\n/);
  const header = lines.findIndex((line) => line.includes("NPU ID") && line.includes("Chip Logic ID"));
  if (header < 0) return [];
  const columns = lines[header].trim().split(/\s{2,}/);
  const cardCol = columns.indexOf("NPU ID");
  const chipCol = columns.indexOf("Chip ID");
  const logicCol = columns.indexOf("Chip Logic ID");
  if (cardCol < 0 || chipCol < 0 || logicCol < 0) return [];
  const ids = new Map<string, number>();
  for (const line of lines.slice(header + 1)) {
    const fields = line.trim().split(/\s+/);
    const key = [fields[cardCol], fields[chipCol], fields[logicCol]];
    if (key.every((v) => /^\d+$/.test(v ?? ""))) ids.set(key.slice(0, 2).join(":"), Number(key[2]));
  }
  const allowed = visible === undefined ? null : new Set(visible.split(",").map((v) => v.trim()).filter((v) => /^\d+$/.test(v)).map(Number));
  const devices = new Map<string, Gpu>();
  let card: string | null = null;
  let name = "";
  let healthy = false;
  let processes = false;
  for (const line of info.split(/\r?\n/)) {
    if (!line.startsWith("|")) continue;
    const fields = line.split("|").slice(1, -1).map((v) => v.trim());
    if (fields.some((v) => v.includes("Process id"))) {
      processes = true;
      continue;
    }
    if (processes) {
      const match = /^(\d+)\s+(\d+)$/.exec(fields[0] ?? "");
      if (match && /^\d+$/.test(fields[1] ?? "")) {
        const device = devices.get(match.slice(1).join(":"));
        if (device) device.processes++;
      }
      continue;
    }
    const board = /^(\d+)\s+(.+)$/.exec(fields[0] ?? "");
    // An A3 chip row can start with "Chip Phy-ID"; its next cell is the PCI bus address.
    if (board && !fields[1]?.includes(":")) {
      card = board[1];
      name = board[2];
      healthy = fields[1] === "OK";
      continue;
    }
    const chip = /^(\d+)(?:\s+\d+)?$/.exec(fields[0] ?? "");
    if (card === null || !healthy || !chip) continue;
    const key = card + ":" + chip[1];
    const index = ids.get(key);
    // HBM is the last field on A2/A3. Do not confuse host memory with HBM.
    const mem = /(\d+)\s*\/\s*(\d+)\s*$/.exec(fields.at(-1) ?? "");
    if (index === undefined || (allowed !== null && !allowed.has(index)) || !mem || Number(mem[2]) === 0) continue;
    devices.set(key, {
      index, physicalIndex: Number(card), uuid: "ascend-" + key, name: "Ascend " + name, backend: "npu",
      computeCapability: null, memoryUsedMiB: Number(mem[1]), memoryTotalMiB: Number(mem[2]), processes: 0,
    });
  }
  return [...devices.values()].sort((a, b) => a.index - b.index);
}
