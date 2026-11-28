/**
 * Where the plugin package is on disk. A workbench installed from a plugin is a copy of its
 * `workbenches/router_lab/` folder inside the Agent State, while `pipeline/`, `tools/` and the
 * bundled `data/` stay in the package under the server's plugin prefix
 * (`<data root>/plugins/node_modules/@penguinharness/router-lab`, a link for `penguin plugin
 * link`). The install receipt beside the workbench (`.plugin.json`) names the plugin; the data
 * root is six levels above the workbench folder
 * (`<root>/projects/<p>/agents/<a>/agent_state/workbenches/<id>`).
 */
import fs from "node:fs";
import path from "node:path";
import { readJson } from "./files.js";

export const PACKAGE_NAME = "@penguinharness/router-lab";

function isPackage(dir: string): boolean {
  const pkg = readJson<{ name?: string }>(path.join(dir, "package.json"));
  return pkg?.name === PACKAGE_NAME;
}

/** The candidates, most specific first; the first that is the package wins. */
export function packageCandidates(workbenchDir: string, configured: string): string[] {
  const out: string[] = [];
  if (configured !== "") out.push(configured);
  // The receipt names the plugin by its library name (`router-lab`), the prefix by its package name.
  const receipt = readJson<{ plugin?: string }>(path.join(workbenchDir, ".plugin.json"));
  const names = [PACKAGE_NAME];
  if (typeof receipt?.plugin === "string" && /^[@\w./-]+$/.test(receipt.plugin)) {
    names.push(receipt.plugin);
    if (!receipt.plugin.startsWith("@")) names.push(`@penguinharness/${receipt.plugin}`);
  }
  const roots = [path.resolve(workbenchDir, "../../../../../..")];
  if (process.env.PENGUIN_HOME) roots.push(process.env.PENGUIN_HOME);
  for (const root of roots)
    for (const name of names) out.push(path.join(root, "plugins", "node_modules", ...name.split("/")));
  return [...new Set(out)];
}

export function locatePackage(workbenchDir: string, configured: string): string | null {
  for (const candidate of packageCandidates(workbenchDir, configured)) {
    let real: string;
    try {
      real = fs.realpathSync(candidate);
    } catch {
      continue;
    }
    if (isPackage(real)) return real;
  }
  return null;
}
