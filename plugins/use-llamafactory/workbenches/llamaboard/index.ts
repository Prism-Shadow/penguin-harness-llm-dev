/**
 * The LlamaFactory workbench's handler: a read-only file server over the runs under
 * `<dataDir>/runs/`, which is where the Skill has the Agent point every LlamaFactory output_dir.
 * The host has no file API, so the page asks this handler for what it shows (lib/routes.ts).
 *
 * It launches no jobs, spawns no processes and writes nothing but the runs folder itself, made
 * here so that `GET /paths` names a folder that exists.
 */
import fs from "node:fs";
import path from "node:path";
import type { WorkbenchPackage, WorkbenchResponse } from "@prismshadow/penguin-server/plugin";
import { createApi } from "./lib/routes.js";

export default {
  modules: {
    Workbench: {
      create({ use }) {
        const runsRoot = path.join(use.host.dataPaths().dataDir, "runs");
        fs.mkdirSync(runsRoot, { recursive: true });
        const api = createApi(runsRoot);
        return {
          api: {
            main: {
              async handle(req): Promise<WorkbenchResponse> {
                const res = api.handle({ method: req.method, path: req.path, query: req.query });
                return { status: res.status, body: res.body };
              },
            },
          },
        };
      },
    },
  },
} satisfies WorkbenchPackage;
