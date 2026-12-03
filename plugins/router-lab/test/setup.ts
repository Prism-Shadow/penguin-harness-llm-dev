/**
 * Every test file runs with a `docker` on PATH ahead of the machine's own that refuses to run:
 * the suite reaches Docker only through its fakes (helpers.ts FakeDocker for the handler's
 * commands, fakeDockerCli for detached jobs), so a test that ever reached the real one — and
 * could retag or remove a real image — fails loudly instead.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const guard = fs.mkdtempSync(path.join(os.tmpdir(), "router-lab-no-docker-"));
fs.writeFileSync(
  path.join(guard, "docker"),
  "#!/bin/sh\necho 'router-lab tests must not run the real docker (use the fakes in test/helpers.ts)' >&2\nexit 97\n",
  { mode: 0o755 },
);
process.env.PATH = `${guard}${path.delimiter}${process.env.PATH ?? ""}`;
process.env.ROUTER_LAB_DOCKER_GUARD = path.join(guard, "docker");
