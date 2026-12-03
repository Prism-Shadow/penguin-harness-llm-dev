/**
 * Every shipped SKILL.md parses with the harness's own SKILL.md reader, `validateSkillDir` from
 * `@prismshadow/skills`. That package is private to the harness repository (not on npm), so the
 * check imports it from a harness checkout named by PENGUIN_HARNESS_DIR, and is skipped, saying
 * so, without one.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { describe, expect, it } from "vitest";

const skills = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../skills");
const harness = process.env.PENGUIN_HARNESS_DIR;
const entry = harness ? path.join(harness, "packages/skills/src/index.ts") : null;
const available = entry !== null && fs.existsSync(entry);

describe.skipIf(!available)("every shipped SKILL.md parses (validateSkillDir from PENGUIN_HARNESS_DIR)", () => {
  for (const name of fs.readdirSync(skills)) {
    it(name, async () => {
      const { validateSkillDir } = (await import(pathToFileURL(entry!).href)) as { validateSkillDir(dir: string): Promise<string[]> };
      expect(await validateSkillDir(path.join(skills, name))).toEqual([]);
    });
  }
});
