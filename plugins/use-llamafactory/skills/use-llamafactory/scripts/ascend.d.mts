export function parseAscendDevices(info: string, mapping: string, visible?: string): Array<{
  index: number;
  uuid: string;
  name: string;
  backend: "npu";
  physicalIndex: number;
  computeCapability: null;
  memoryUsedMiB: number;
  memoryTotalMiB: number;
  processes: number;
}>;
