/**
 * How a run is started, as data: the argv of `docker run` and the environment of a CLI run.
 *
 * Nothing the user typed reaches a shell. Both runners run the same constant script in the run's
 * own folder: LlamaFactory reads `config.yaml` there (the YAML the handler checked and wrote), its
 * output goes to `running_log.txt`, and the exit marker the task list reads is appended when it
 * ends. The run name only ever appears as a validated folder name (./run-names.ts) inside a
 * container name and a label value; GPU indexes are integers.
 *
 * Variables a run needs from the server's environment — a Hub mirror, a token, a proxy — are
 * handed to `docker run` by name only (`-e NAME`): Docker copies the value from its own
 * environment, so no value ever appears in an argv, a log or a response.
 */
import { createHash } from "node:crypto";
import fs from "node:fs";

/** The one shell line either runner runs, in the run's folder. */
export const RUN_SCRIPT =
  'llamafactory-cli train config.yaml > running_log.txt 2>&1; echo "llamafactory-cli exited with status $?" >> running_log.txt';

/**
 * What a run takes from the server's environment, when set there. Not `ALL_PROXY` / `all_proxy`:
 * it is usually a SOCKS proxy (`socks5://…`), and httpx in LlamaFactory's image has no SOCKS
 * support (`socksio`), so passing it on fails every model download; `HTTP(S)_PROXY` carry the
 * same proxy as HTTP.
 */
export const PASS_THROUGH_ENV = [
  "HF_ENDPOINT",
  "HF_TOKEN",
  "HUGGING_FACE_HUB_TOKEN",
  "HF_HUB_OFFLINE",
  "USE_MODELSCOPE_HUB",
  "MODELSCOPE_API_TOKEN",
  "USE_OPENMIND_HUB",
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "NO_PROXY",
  "http_proxy",
  "https_proxy",
  "no_proxy",
] as const;

/**
 * How torch's CUDA allocator runs a training: `expandable_segments:True` lets it grow segments
 * instead of leaving freed blocks it cannot reuse, which roughly halves a LoRA run's reserved
 * memory on these models (router-lab's own training script sets it too). A value set in the
 * server's environment wins.
 */
export const ALLOC_CONF_DEFAULT = "expandable_segments:True";
const allocConf = (env: NodeJS.ProcessEnv): string => env.PYTORCH_CUDA_ALLOC_CONF || ALLOC_CONF_DEFAULT;

/** Where the model cache is mounted inside a container. */
export const CONTAINER_HF_HOME = "/hf";

/** `lf-<run>-<6 hex of the runs root>`: readable, and two workbenches' runs of one name never collide. */
export function containerName(run: string, runsRoot: string): string {
  return `lf-${run}-${createHash("sha256").update(runsRoot).digest("hex").slice(0, 6)}`;
}

export interface DockerRun {
  image: string;
  container: string;
  /** The value of the run label: the run's folder. */
  runDir: string;
  datasetsDir: string;
  /** The host folder mounted as the model cache. */
  hfCache: string;
  gpus: readonly number[];
  /** The server's uid and gid, so every file the run writes is the server user's; null where there are none. */
  user: { uid: number; gid: number } | null;
  env: NodeJS.ProcessEnv;
}

export function dockerRunArgs(o: DockerRun, label: string): string[] {
  const args = ["run", "-d", "--rm", "--init", "--name", o.container, "--label", `${label}=${o.runDir}`];
  // `--gpus` reads its value as CSV: a list of devices goes in quotes to stay one field.
  args.push("--gpus", o.gpus.length === 1 ? `device=${o.gpus[0]}` : `"device=${o.gpus.join(",")}"`);
  // The host network lets a run reach a proxy or a mirror on the host's loopback.
  args.push("--ipc", "host", "--network", "host");
  if (o.user !== null) args.push("--user", `${o.user.uid}:${o.user.gid}`);
  // A uid without a passwd entry needs USER and LOGNAME, or torch fails in getpwuid().
  for (const kv of ["HOME=/tmp", "USER=lf", "LOGNAME=lf", "MPLCONFIGDIR=/tmp", "PYTHONUNBUFFERED=1", "DISABLE_VERSION_CHECK=1"]) args.push("-e", kv);
  args.push("-e", `HF_HOME=${CONTAINER_HF_HOME}`);
  args.push("-e", `PYTORCH_CUDA_ALLOC_CONF=${allocConf(o.env)}`);
  for (const name of PASS_THROUGH_ENV) if (o.env[name] !== undefined && o.env[name] !== "") args.push("-e", name);
  args.push("-v", `${o.hfCache}:${CONTAINER_HF_HOME}`);
  args.push("-v", `${o.runDir}:${o.runDir}`);
  args.push("-v", `${o.datasetsDir}:${o.datasetsDir}:ro`);
  args.push("-w", o.runDir);
  args.push(o.image, "sh", "-c", RUN_SCRIPT);
  return args;
}

/** The environment of a CLI run: the server's, with the run's GPUs and an unbuffered log. */
export function cliEnv(env: NodeJS.ProcessEnv, gpus: readonly number[], hfHome: string | null): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = { ...env, CUDA_VISIBLE_DEVICES: gpus.join(","), PYTHONUNBUFFERED: "1", DISABLE_VERSION_CHECK: "1", PYTORCH_CUDA_ALLOC_CONF: allocConf(env) };
  if (out.ASCEND_RT_VISIBLE_DEVICES === undefined && gpus.length > 0 && gpus.every((g) => fs.existsSync(`/dev/davinci${g}`))) out.ASCEND_RT_VISIBLE_DEVICES = gpus.join(",");
  if (hfHome !== null) out.HF_HOME = hfHome;
  return out;
}
