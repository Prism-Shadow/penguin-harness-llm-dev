#!/usr/bin/env node
// The use-llamafactory Skill's helper. Two halves:
//
// - The workbench, through the LlamaFactory workbench's API with this Session's injected server
//   URL, token, Project and Agent (the token goes in a header only and is never printed):
//     node lf.mjs paths                   {"workDir", "runsRoot", "datasetsDir", "draftsDir"}: the
//                                         work folder the user chose, where every run's output_dir
//                                         goes and where datasets go
//     node lf.mjs datasets                the datasets a run can use: LlamaFactory's demos and the
//                                         user's, with their files, formats and row counts
//     node lf.mjs register <file> [name]  registers a .json / .jsonl file you put directly in the
//                                         datasets folder: the workbench detects its format, counts
//                                         its rows and writes its dataset_info.json entry
//     node lf.mjs launch <config.yaml> --name <run> [--gpus 0,1]
//                                         starts a run the user confirmed, through the workbench:
//                                         it checks the config as its own launch page does, writes
//                                         it as the run's config.yaml and starts it (or queues it for
//                                         its GPUs). Prints "Started <run>: <link to its task page>",
//                                         or why it was refused and exits 1. Without --gpus: the
//                                         first GPU the workbench sees free
//     node lf.mjs runs                    every run: status, step, loss, best eval loss
//     node lf.mjs run <run>               one run's summary
//     node lf.mjs log <run> [lines=60]    the end of its running_log.txt
//     node lf.mjs watch <run> [minutes=60]
//                                         polls until the run is done, failed or stopped, printing
//                                         a line whenever it moves; exit 0 done, 1 failed or
//                                         stopped, 3 still running when the time is up, 4 the
//                                         workbench could not be read for several polls in a row
//     node lf.mjs rsi status <assist>     an RSI the user started from the workbench ("RSI
//                                         self-evolution"): the baseline and each round with its
//                                         learning rate, status and eval loss curve
//     node lf.mjs rsi round <assist> --lr <rate> --why "<reason>"
//                                         asks the workbench for the RSI's next round: it starts
//                                         the baseline's config with only learning_rate changed and
//                                         prints "Started <run>: <link>"; exit 1 when refused (the
//                                         user stopped it, both rounds used, the last still running)
//     node lf.mjs rsi finish <assist> --best <run> --summary "<text>"
//                                         records the RSI's conclusion for the user
// - A look at this machine, run in your own shell (nothing goes through the workbench):
//     node lf.mjs check                   llamafactory-cli, Docker and its LlamaFactory images (the
//                                         torch and CUDA inside each), the GPUs
//
// LF_AGENT reaches another Agent's workbench, LF_WORKBENCH another workbench id.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";

const env = process.env;
const workbench = env.LF_WORKBENCH ?? "llamaboard";
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function apiPrefix() {
  const { PENGUIN_API_URL: base, PENGUIN_API_TOKEN: token, PENGUIN_PROJECT_ID: project } = env;
  const agent = env.LF_AGENT ?? env.PENGUIN_AGENT_ID;
  if (!base || !token || !project || !agent) {
    console.error(
      "lf.mjs reads the workbench from inside a PenguinHarness Session: it needs PENGUIN_API_URL, PENGUIN_API_TOKEN, PENGUIN_PROJECT_ID and PENGUIN_AGENT_ID.",
    );
    process.exit(2);
  }
  const path = `/api/projects/${encodeURIComponent(project)}/agents/${encodeURIComponent(agent)}/workbenches/${encodeURIComponent(workbench)}/api`;
  return { base, token, path };
}

const redact = (text) => (env.PENGUIN_API_TOKEN ? text.replaceAll(env.PENGUIN_API_TOKEN, "[redacted]") : text);

function request(method, route, body) {
  const { base, token, path } = apiPrefix();
  const url = new URL(path + route, base);
  const payload = body === undefined ? null : JSON.stringify(body);
  const headers = { authorization: `Bearer ${token}`, ...(payload !== null ? { "content-type": "application/json" } : {}) };
  return new Promise((resolve, reject) => {
    // Straight to the injected server: a shell proxy must not carry loopback requests.
    const req = (url.protocol === "https:" ? https : http).request(
      url,
      { method, headers, timeout: 30000 },
      (res) => {
        let text = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => (text += chunk));
        res.on("end", () => {
          let json = null;
          try {
            json = text === "" ? null : JSON.parse(text);
          } catch {
            json = { raw: text.slice(0, 2000) };
          }
          resolve({ status: res.statusCode ?? 0, json });
        });
      },
    );
    req.on("timeout", () => req.destroy(new Error(`${method} ${route} timed out`)));
    req.on("error", reject);
    req.end(payload ?? undefined);
  });
}

async function getOk(route) {
  return ok(await request("GET", route));
}

async function postOk(route, body) {
  return ok(await request("POST", route, body));
}

function ok({ status, json }) {
  if (status < 200 || status >= 300) {
    const message = json?.error?.message ?? `HTTP ${status}`;
    if (status === 404 && json?.error?.code !== "no_such_run" && json?.error?.code !== "no_such_rsi")
      throw new Error(`${message} — is the LlamaFactory workbench installed on this Agent? (workbench id: ${workbench})`);
    throw new Error(message);
  }
  return json;
}

const runRoute = (run, rest = "") => `/runs/${encodeURIComponent(run)}${rest}`;
const fmt = (n, digits = 4) => (typeof n === "number" ? n.toFixed(digits) : "-");

function line(run) {
  const parts = [run.status];
  if (run.step !== null) parts.push(run.totalSteps !== null ? `step ${run.step}/${run.totalSteps}` : `step ${run.step}`);
  if (run.latestLoss !== null) parts.push(`loss ${fmt(run.latestLoss)}`);
  if (run.bestEvalLoss !== null) parts.push(`best eval_loss ${fmt(run.bestEvalLoss)}`);
  if (run.remaining) parts.push(`${run.remaining} left`);
  if (run.statusDetail && run.status !== "running") parts.push(run.statusDetail);
  return parts.join(" · ");
}

/** Polls in a row that may fail (a server restart, a timeout) before `watch` gives up. */
const WATCH_RETRIES = 8;

async function watch(run, minutes) {
  const until = Date.now() + minutes * 60000;
  const interval = Number(env.LF_WATCH_INTERVAL_MS ?? 15000);
  let last = "";
  let failures = 0;
  for (;;) {
    let summary;
    try {
      ({ run: summary } = await getOk(runRoute(run)));
      failures = 0;
    } catch (error) {
      if (error instanceof Error && /^No run /.test(error.message)) throw error;
      failures++;
      console.log(`${new Date().toISOString().slice(11, 19)} ${run}: could not read the workbench (${redact(error instanceof Error ? error.message : String(error))})`);
      if (failures >= WATCH_RETRIES) {
        console.log(`Gave up after ${failures} failed reads; the run itself may still be going. Run watch again.`);
        return 4;
      }
      await sleep(interval);
      continue;
    }
    const now = line(summary);
    if (now !== last) console.log(`${new Date().toISOString().slice(11, 19)} ${run}: ${now}`);
    last = now;
    if (summary.status === "done") return 0;
    if (summary.status === "failed" || summary.status === "stopped") {
      const log = await getOk(runRoute(run, "/log?lines=30"));
      if (log.lines.length > 0) console.log(`--- the end of ${run}/running_log.txt ---\n${log.lines.join("\n")}`);
      return 1;
    }
    if (Date.now() > until) {
      console.log(`${run} is still running after ${minutes} min; run watch again to keep waiting.`);
      return 3;
    }
    await sleep(interval);
  }
}

/** A refused launch's problems, one line each, in words the Agent can act on. */
function problemLine(p) {
  const at = p.line !== undefined ? `line ${p.line}: ` : "";
  const what = {
    syntax: "not a flat `key: value` line",
    nested: "lists and nested settings are not supported: flat `key: value` lines only",
    duplicate: `${p.key} is set twice`,
    anchor: "anchors, aliases and tags are not supported",
    escape: "use single quotes instead of backslash escapes",
    multi_doc: "one YAML document only",
    too_large: "the YAML is too long",
    missing: `${p.key} is missing`,
    nothing_to_do: "set do_train: true",
    path_value: `${p.key} may not name a path outside the run`,
    model_id: "model_name_or_path must be a Hugging Face id such as Qwen/Qwen3.5-0.8B",
    dataset_dir: "dataset_dir must be the datasets folder from `paths` (or <datasets>), or <builtin> / /app/data for the Docker image's demos",
    builtin_needs_docker: "the demo datasets come with the Docker image, and runs here do not start in Docker",
    unknown_dataset: `${p.value} is not registered in the datasets folder (register it first)`,
    bad_run_name: "the run name may hold letters, digits, '.', '_' and '-' only",
    run_exists: `a run named ${p.value} already exists: use a new name`,
    no_gpu: "no GPU given",
    unknown_gpu: `GPU ${p.value} is not on this machine`,
    not_ready: `this machine cannot start runs yet (${p.value ?? "see the workbench"})`,
  }[p.code];
  return `  - ${at}${what ?? p.code}`;
}

/** `--name <run> --gpus 0,1` out of the arguments after the config file. */
function launchArgs(args) {
  const out = { name: null, gpus: null };
  for (let i = 0; i < args.length; i++) {
    const flag = args[i];
    const value = args[i + 1];
    if ((flag === "--name" || flag === "--gpus") && value !== undefined) {
      if (flag === "--name") out.name = value;
      else out.gpus = value.split(",").filter((g) => g.trim() !== "").map((g) => Number(g.trim()));
      i++;
    } else return null;
  }
  return out.name !== null && (out.gpus === null || out.gpus.every((g) => Number.isInteger(g) && g >= 0)) ? out : null;
}

async function launch(file, args) {
  const opts = launchArgs(args);
  if (opts === null) {
    console.error("usage: node lf.mjs launch <config.yaml> --name <run> [--gpus 0,1]");
    return 2;
  }
  let yaml;
  try {
    yaml = fs.readFileSync(file, "utf8");
  } catch (error) {
    console.error(`Could not read ${file}: ${error instanceof Error ? error.message : String(error)}`);
    return 2;
  }
  let gpus = opts.gpus;
  if (gpus === null) {
    const env = await getOk("/env");
    const free = env.gpus.find((g) => g.run === null && !g.external) ?? env.gpus[0];
    gpus = free === undefined ? [] : [free.index];
  }
  let { status, json } = await request("POST", "/runs", { name: opts.name, yaml, gpus });
  if (status === 400 && gpus.length === 1 && json?.problems?.some((p) => p.code === "unknown_gpu")) {
    const env = await getOk("/env");
    if (env.gpus.length === 1 && /^Ascend\b/i.test(env.gpus[0].name)) {
      gpus = [env.gpus[0].index];
      ({ status, json } = await request("POST", "/runs", { name: opts.name, yaml, gpus }));
    }
  }
  if (status === 201) {
    const run = json.run;
    const where = json.link ? `: ${json.link}` : " (open it in the LlamaFactory tab's task list)";
    console.log(`Started ${run.name}${where}`);
    console.log(`${run.status} on GPU ${gpus.join(", ")}`);
    return 0;
  }
  console.error(`Not started: ${json?.error?.message ?? `HTTP ${status}`}`);
  for (const p of json?.problems ?? []) console.error(problemLine(p));
  return 1;
}

/** `--lr 5e-5 --why "…"` and the like: the flags named in `names`, each with one value. */
function flags(args, names) {
  const out = {};
  for (let i = 0; i < args.length; i += 2) {
    const flag = args[i]?.replace(/^--/, "");
    if (!names.includes(flag) || args[i + 1] === undefined) return null;
    out[flag] = args[i + 1];
  }
  return names.every((n) => typeof out[n] === "string") ? out : null;
}

function rsiLines(view) {
  const lines = [`RSI ${view.id}: ${view.status}${view.stopped ? ", stopped by the user" : ""}; ${view.entries.length - 1} of ${view.maxRounds} rounds started.`];
  for (const e of view.entries) {
    const head = e.round === 0 ? "Baseline" : `Round ${e.round}`;
    const lr = e.lr === null ? "learning_rate not set" : `learning_rate ${e.lr}`;
    const step = e.step !== null ? `, step ${e.step}${e.totalSteps !== null ? `/${e.totalSteps}` : ""}` : "";
    lines.push(`${head}: ${e.run} — ${lr}, ${e.status}${step}${e.latestLoss !== null ? `, loss ${fmt(e.latestLoss)}` : ""}`);
    if (e.why) lines.push(`  why: ${e.why}`);
    if (e.evalLoss.length > 0) {
      lines.push(`  eval loss (step: value): ${e.evalLoss.map(([s, v]) => `${s}: ${fmt(v)}`).join(", ")}`);
      lines.push(`  best eval loss ${fmt(e.bestEvalLoss)} at step ${e.bestEvalStep}`);
    } else lines.push("  eval loss: none yet");
  }
  lines.push(view.best !== null ? `Lowest best eval loss so far: ${view.best}.` : "No finished run with an eval loss yet.");
  if (view.conclusion !== null) lines.push(`Concluded: best ${view.conclusion.best} — ${view.conclusion.summary}`);
  return lines.join("\n");
}

async function rsi(sub, id, args) {
  if (!id) {
    console.error('usage: node lf.mjs rsi status <assist> | rsi round <assist> --lr <rate> --why "<reason>" | rsi finish <assist> --best <run> --summary "<text>"');
    return 2;
  }
  const route = `/assists/${encodeURIComponent(id)}/rsi`;
  if (sub === "status" && args.length === 0) {
    console.log(rsiLines(await getOk(route)));
    return 0;
  }
  const opts = sub === "round" ? flags(args, ["lr", "why"]) : sub === "finish" ? flags(args, ["best", "summary"]) : null;
  if (opts === null) return rsi(undefined, undefined, []);
  const body = sub === "round" ? { lr: Number(opts.lr), why: opts.why } : { best: opts.best, summary: opts.summary };
  const { status, json } = await request("POST", `${route}/${sub}`, body);
  if (status >= 200 && status < 300) {
    if (sub === "round") {
      console.log(`Started ${json.run}${json.link ? `: ${json.link}` : ""}`);
      console.log(`Round ${json.round}, learning_rate ${json.lr}, on GPU ${json.gpus.join(", ")}. Wait for it with: watch ${json.run} 30`);
    } else console.log(`Recorded: best ${opts.best}.`);
    return 0;
  }
  console.error(`Refused: ${json?.error?.message ?? `HTTP ${status}`}`);
  for (const p of json?.problems ?? []) console.error(problemLine(p));
  return 1;
}

function sh(cmd, args, timeout = 20000) {
  const r = spawnSync(cmd, args, { encoding: "utf8", timeout });
  return r.error || r.status !== 0 ? null : r.stdout.trim();
}

/**
 * The torch and CUDA versions inside an image, read without a GPU. A torch built for CUDA 12.8 or
 * newer runs on compute capability 12.x (Blackwell); `torch.cuda.get_arch_list()` would need a GPU
 * in the container to answer, so it is not asked.
 */
function probeImage(image) {
  const out = sh("docker", ["run", "--rm", "--entrypoint", "python", image, "-c", "import torch; print(torch.__version__, torch.version.cuda)"], 120000);
  const [torch = null, cuda = null] = (out?.split("\n").pop() ?? "").split(" ");
  const [major = 0, minor = 0] = (cuda ?? "").split(".").map(Number);
  return { torch, cuda: cuda === "None" ? null : cuda, runsOnComputeCapability12: major > 12 || (major === 12 && minor >= 8) };
}

function check() {
  const which = sh("sh", ["-c", "command -v llamafactory-cli"]);
  const docker = sh("docker", ["version", "--format", "{{.Server.Version}}"]);
  const images = docker
    ? (sh("docker", ["images", "--format", "{{.Repository}}:{{.Tag}}\t{{.Size}}"]) ?? "")
        .split("\n")
        .filter((row) => /llama-?factory/i.test(row))
        .slice(0, 8)
        .map((row) => {
          const [image, size] = row.split("\t");
          return { image, size, ...probeImage(image) };
        })
    : [];
  const gpus = (sh("nvidia-smi", ["--query-gpu=index,name,compute_cap,memory.used,memory.total", "--format=csv,noheader,nounits"]) ?? "")
    .split("\n")
    .filter((row) => row.trim() !== "")
    .map((row) => {
      const [index, name, cap, used, total] = row.split(",").map((x) => x.trim());
      return { index: Number(index), name, computeCapability: cap, memoryUsedMiB: Number(used), memoryTotalMiB: Number(total) };
    });
  if (gpus.length === 0) {
    for (const line of (sh("npu-smi", ["info"]) ?? "").split("\n")) {
      if (!line.trim().startsWith("|")) continue;
      const cells = line.split("|").slice(1, -1).map((c) => c.trim());
      if (cells.length !== 3 || /^(?:NPU|Chip)\b/i.test(cells[0] ?? "")) continue;
      const dev = /^(\d+)\s+(\S.*)$/.exec(cells[0] ?? "");
      if (dev && !/^\d+$/.test(dev[2])) {
        const raw = dev[2].trim();
        gpus.push({ index: gpus.length, name: /^ascend\b/i.test(raw) ? raw : `Ascend ${raw}`, computeCapability: null, memoryUsedMiB: 0, memoryTotalMiB: 0 });
      } else if (/^\d+$/.test(cells[0] ?? "") && gpus.length > 0 && gpus[gpus.length - 1].memoryTotalMiB === 0) {
        const pairs = [...(cells[2] ?? "").matchAll(/(\d+)\s*\/\s*(\d+)/g)];
        const mem = [...pairs].reverse().find((m) => Number(m[2]) > 0) ?? pairs[pairs.length - 1];
        if (mem) {
          gpus[gpus.length - 1].memoryUsedMiB = Number(mem[1]);
          gpus[gpus.length - 1].memoryTotalMiB = Number(mem[2]);
        }
      }
    }
  }
  const blackwell = gpus.some((g) => Number.parseFloat(g.computeCapability) >= 12);
  console.log(
    JSON.stringify(
      {
        llamafactoryCli: which || null,
        llamafactoryVersion: which ? (sh("llamafactory-cli", ["version"])?.match(/\d+\.\d+\.\d+[\w.]*/)?.[0] ?? null) : null,
        docker: docker || null,
        images,
        gpus,
        needsCu128Image: blackwell,
      },
      null,
      2,
    ),
  );
}

const [cmd, a, b, ...more] = process.argv.slice(2);
try {
  if (cmd === "paths") console.log(JSON.stringify(await getOk("/paths"), null, 2));
  else if (cmd === "datasets") {
    const { builtin, user, datasetsDir } = await getOk("/datasets");
    const row = (d) => `  ${d.name}${d.file ? ` (${d.file})` : ""}: ${[d.format ?? "format unknown", d.rows !== null ? `${d.rows} rows` : null, `for ${d.stages.join("/")}`, d.unregistered ? "not registered yet" : null].filter(Boolean).join(", ")}`;
    console.log(`LlamaFactory demos (dataset_dir: <builtin> in the workbench, /app/data in its Docker image):`);
    console.log(builtin.length > 0 ? builtin.map(row).join("\n") : "  none here (they come with the Docker image)");
    console.log(`The user's datasets (${datasetsDir ?? "the datasets folder"}):`);
    console.log(user.length > 0 ? user.map(row).join("\n") : "  none yet");
  } else if (cmd === "register" && a) {
    const got = await postOk("/datasets/register", b ? { file: a, name: b } : { file: a });
    console.log(`Registered ${got.name}: ${got.format}, ${got.rows} rows.`);
  }
  else if (cmd === "launch" && a) process.exitCode = await launch(a, [b, ...more].filter((x) => x !== undefined));
  else if (cmd === "runs") {
    const { runs } = await getOk("/runs");
    if (runs.length === 0) console.log("No runs yet.");
    for (const run of runs) console.log(`${run.name}: ${line(run)}`);
  } else if (cmd === "run" && a) console.log(redact(JSON.stringify((await getOk(runRoute(a))).run, null, 2)));
  else if (cmd === "log" && a) {
    const log = await getOk(runRoute(a, `/log?lines=${Number(b ?? 60)}`));
    console.log(log.file === null ? `${a} has no running_log.txt.` : log.lines.join("\n"));
  } else if (cmd === "watch" && a) {
    const minutes = Number(b ?? 60);
    if (!Number.isFinite(minutes) || minutes <= 0) {
      console.error(`watch takes the minutes to wait as a number, e.g. 60 (got "${b}").`);
      process.exitCode = 2;
    } else process.exitCode = await watch(a, minutes);
  }
  else if (cmd === "rsi") process.exitCode = await rsi(a, b, more);
  else if (cmd === "check") check();
  else {
    console.error(
      "usage: node lf.mjs paths | datasets | register <file> [name] | launch <config.yaml> --name <run> [--gpus 0,1] | runs | run <run> | log <run> [lines] | watch <run> [minutes] | rsi status|round|finish <assist> … | check",
    );
    process.exitCode = 2;
  }
} catch (error) {
  console.error(redact(error instanceof Error ? error.message : String(error)));
  process.exitCode = 1;
}
