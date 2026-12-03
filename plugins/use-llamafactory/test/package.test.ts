/**
 * The package as the plugin library reads it, after `npm run build` wrote ifaces.json: its card,
 * the use-llamafactory Skill with a dated version and its helper and references, and the
 * llamaboard workbench with its own dated version and one tab — read with the library's own
 * reader, the check a link or an install goes through.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readLibraryPackage } from "@prismshadow/penguin-core";
import { describe, expect, it } from "vitest";

const pkg = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

describe("the plugin package", () => {
  it("carries the card, the Skill and the workbench the library can install", () => {
    const read = readLibraryPackage(pkg) as unknown as {
      name: string;
      packageName: string;
      title: string;
      skills: { name: string; version: string; files?: Record<string, string> }[];
      workbenches: { name: string; version: string; files: Record<string, string> }[];
    };
    expect(read).toMatchObject({ name: "use-llamafactory", packageName: "@penguinharness/use-llamafactory", title: "LlamaFactory" });
    expect(read.skills.map((s) => s.name)).toEqual(["use-llamafactory"]);
    expect(read.skills[0]!.version).toMatch(/^\d{4}\.\d{2}\.\d{2}\.\d+$/);
    expect(Object.keys(read.skills[0]!.files ?? {})).toEqual(
      expect.arrayContaining(["scripts/lf.mjs", "reference/docker/Dockerfile", "reference/examples/sft_lora.yaml"]),
    );
    const wb = read.workbenches[0]!;
    expect(wb.name).toBe("llamaboard");
    expect(wb.version).toMatch(/^\d{4}\.\d{2}\.\d{2}\.\d+$/);
    expect(Object.keys(wb.files)).toEqual(expect.arrayContaining(["index.ts", "package.json", "ui/index.html", "ui/app.tsx", "ui/icon.svg"]));
    const manifest = JSON.parse(wb.files["package.json"]!);
    expect(manifest.penguin.modules[0].contributes["WebModule.sessionTabs"]).toHaveLength(1);
  });
});
