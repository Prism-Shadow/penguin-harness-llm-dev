/**
 * The Skill's helper, `scripts/lf.mjs`, against a fake PenguinHarness server.
 *
 * Given a Session's injected server URL, token, Project and Agent,
 * when the Agent asks for the runs root, registers a dataset, starts a run the user confirmed or
 * watches one,
 * then the helper reads the workbench's routes with the token in a header only — never printing
 * it — and its exit code says how the run ended, or that a launch was refused.
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { FORM_YAML as YAML, logLine, Studio, tempDir } from "./helpers.js";

const HELPER = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../skills/use-llamafactory/scripts/lf.mjs");
const TOKEN = "test-token-0123456789abcdef";
const PREFIX = "/api/projects/proj1/agents/agent1/workbenches/llamaboard/api";

type Route = (url: string, method: string, body: string) => { status: number; body: unknown };

const servers: http.Server[] = [];
afterEach(async () => {
  await Promise.all(servers.splice(0).map((s) => new Promise((resolve) => s.close(resolve))));
});

async function fakeServer(route: Route): Promise<{ url: string; seen: { url: string; auth: string | undefined; method?: string; body?: string }[] }> {
  const seen: { url: string; auth: string | undefined; method?: string; body?: string }[] = [];
  const server = http.createServer((req, res) => {
    let text = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => (text += chunk));
    req.on("end", () => {
      const method = req.method ?? "GET";
      seen.push(method === "GET" ? { url: req.url ?? "", auth: req.headers.authorization } : { url: req.url ?? "", auth: req.headers.authorization, method, body: text });
      const { status, body } = route(req.url ?? "", method, text);
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(body));
    });
  });
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, seen };
}

function run(args: string[], env: Record<string, string>): Promise<{ code: number | null; out: string; err: string }> {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [HELPER, ...args], { env: { PATH: process.env.PATH ?? "", ...env } });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d));
    child.stderr.on("data", (d) => (err += d));
    child.on("close", (code) => resolve({ code, out, err }));
  });
}

const sessionEnv = (url: string) => ({
  PENGUIN_API_URL: url,
  PENGUIN_API_TOKEN: TOKEN,
  PENGUIN_PROJECT_ID: "proj1",
  PENGUIN_AGENT_ID: "agent1",
  LF_WATCH_INTERVAL_MS: "10",
});

const summary = (status: string, step: number) => ({
  name: "demo",
  status,
  statusDetail: status === "failed" ? "torch.OutOfMemoryError: CUDA out of memory." : null,
  step,
  totalSteps: 30,
  latestLoss: 1.5,
  bestEvalLoss: null,
  remaining: status === "running" ? "0:01:00" : null,
});

describe("the helper", () => {
  it("prints the runs root the workbench names, sending the token only in a header", async () => {
    const server = await fakeServer((url) =>
      url === `${PREFIX}/paths` ? { status: 200, body: { runsRoot: "/data/app/data/llamaboard/runs" } } : { status: 404, body: {} },
    );
    const { code, out, err } = await run(["paths"], sessionEnv(server.url));
    expect(code).toBe(0);
    expect(JSON.parse(out)).toEqual({ runsRoot: "/data/app/data/llamaboard/runs" });
    expect(server.seen).toEqual([{ url: `${PREFIX}/paths`, auth: `Bearer ${TOKEN}` }]);
    expect(out + err).not.toContain(TOKEN);
  });

  it("watches a run until it is done and exits 0", async () => {
    let calls = 0;
    const server = await fakeServer(() => {
      calls++;
      return { status: 200, body: { run: summary(calls < 3 ? "running" : "done", calls * 10) } };
    });
    const { code, out } = await run(["watch", "demo", "1"], sessionEnv(server.url));
    expect(code).toBe(0);
    expect(out).toContain("demo: running · step 10/30 · loss 1.5000 · 0:01:00 left");
    expect(out).toContain("demo: done · step 30/30");
  });

  it("exits 1 for a failed run and prints the error and the end of its log", async () => {
    const server = await fakeServer((url) =>
      url.includes("/log")
        ? { status: 200, body: { run: "demo", file: "running_log.txt", lines: ["Traceback (most recent call last):", "torch.OutOfMemoryError: CUDA out of memory."] } }
        : { status: 200, body: { run: summary("failed", 3) } },
    );
    const { code, out } = await run(["watch", "demo", "1"], sessionEnv(server.url));
    expect(code).toBe(1);
    expect(out).toContain("failed · step 3/30");
    expect(out).toContain("CUDA out of memory");
    expect(out).toContain("--- the end of demo/running_log.txt ---");
  });

  it("keeps watching through a server that fails a few polls (a restart), and refuses minutes that are not a number", async () => {
    let calls = 0;
    const server = await fakeServer(() => {
      calls++;
      if (calls <= 2) return { status: 503, body: { error: { code: "unavailable", message: "restarting" } } };
      return { status: 200, body: { run: summary("done", 30) } };
    });
    const { code, out } = await run(["watch", "demo", "1"], sessionEnv(server.url));
    expect(code).toBe(0);
    expect(out).toContain("could not read the workbench (restarting)");
    expect(out).toContain("demo: done · step 30/30");
    expect((await run(["watch", "demo", "60m"], sessionEnv(server.url))).code).toBe(2);
  });

  it("refuses to run outside a Session", async () => {
    const { code, err } = await run(["paths"], {});
    expect(code).toBe(2);
    expect(err).toContain("PENGUIN_API_URL");
  });

  it("registers a file the Agent put in the datasets folder, and says why when the workbench refuses", async () => {
    const server = await fakeServer((url, method, body) => {
      if (url !== `${PREFIX}/datasets/register` || method !== "POST") return { status: 404, body: {} };
      const { file } = JSON.parse(body) as { file: string };
      return file === "router_train.jsonl"
        ? { status: 201, body: { name: "router", format: "alpaca", rows: 800, samples: [] } }
        : { status: 400, body: { error: { code: "register_no_file", message: "There is no such regular file in the datasets folder (a link is not followed)." } } };
    });
    const ok = await run(["register", "router_train.jsonl", "router"], sessionEnv(server.url));
    expect(ok.code).toBe(0);
    expect(ok.out.trim()).toBe("Registered router: alpaca, 800 rows.");
    expect(server.seen[0]).toEqual({ url: `${PREFIX}/datasets/register`, auth: `Bearer ${TOKEN}`, method: "POST", body: JSON.stringify({ file: "router_train.jsonl", name: "router" }) });

    const refused = await run(["register", "missing.jsonl"], sessionEnv(server.url));
    expect(refused.code).toBe(1);
    expect(refused.err).toContain("no such regular file");
    expect(refused.out + refused.err).not.toContain(TOKEN);
  });

  it("starts a run the user confirmed from a config file, on the first free GPU, and prints its task link", async () => {
    const server = await fakeServer((url, method) => {
      if (url === `${PREFIX}/env` && method === "GET") return { status: 200, body: { gpus: [{ index: 0, run: "busy-run", external: false }, { index: 1, run: null, external: false }] } };
      if (url === `${PREFIX}/runs` && method === "POST") {
        return { status: 201, body: { run: { name: "router-lora", status: "running" }, link: "/app/proj1/agent1/llamaboard/main?at=%2Ftasks%2Frouter-lora" } };
      }
      return { status: 404, body: {} };
    });
    const file = path.join(tempDir(), "router.yaml");
    fs.writeFileSync(file, YAML);
    const { code, out } = await run(["launch", file, "--name", "router-lora"], sessionEnv(server.url));
    expect(code).toBe(0);
    expect(out).toContain("Started router-lora: /app/proj1/agent1/llamaboard/main?at=%2Ftasks%2Frouter-lora");
    expect(server.seen.at(-1)).toEqual({ url: `${PREFIX}/runs`, auth: `Bearer ${TOKEN}`, method: "POST", body: JSON.stringify({ name: "router-lora", yaml: YAML, gpus: [1] }) });
  });

  it("says why a launch was refused, problem by problem, and exits 1", async () => {
    const server = await fakeServer((url, method) =>
      url === `${PREFIX}/runs` && method === "POST"
        ? { status: 400, body: { error: { code: "config_refused", message: "The run was not started: see problems." }, problems: [{ code: "run_exists", value: "router-lora" }, { code: "model_id", key: "model_name_or_path", line: 2 }] } }
        : { status: 404, body: {} },
    );
    const file = path.join(tempDir(), "router.yaml");
    fs.writeFileSync(file, YAML);
    const { code, out, err } = await run(["launch", file, "--name", "router-lora", "--gpus", "0,1"], sessionEnv(server.url));
    expect(code).toBe(1);
    expect(out).not.toContain("Started");
    expect(err).toContain("Not started: The run was not started: see problems.");
    expect(err).toContain("a run named router-lora already exists: use a new name");
    expect(err).toContain("line 2: model_name_or_path must be a Hugging Face id");
    expect(JSON.parse(server.seen[0]!.body!)).toMatchObject({ name: "router-lora", gpus: [0, 1] });
    expect((await run(["launch", file], sessionEnv(server.url))).code).toBe(2);
  });
});

/** The workbench's real handler behind a PenguinHarness-shaped URL, as the helper reaches it in a Session. */
async function studioServer(st: Studio): Promise<string> {
  const server = http.createServer((req, res) => {
    let text = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => (text += chunk));
    req.on("end", () => {
      const url = new URL(req.url ?? "", "http://x");
      const ok = req.headers.authorization === `Bearer ${TOKEN}` && url.pathname.startsWith(PREFIX);
      void (ok ? st.call(req.method ?? "GET", url.pathname.slice(PREFIX.length), { query: Object.fromEntries(url.searchParams), body: text === "" ? undefined : JSON.parse(text) }) : Promise.resolve({ status: 401, body: {} })).then((r) => {
        res.writeHead(r.status, { "content-type": "application/json" });
        res.end(JSON.stringify(r.body));
      });
    });
  });
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

describe("the helper in an RSI, against the workbench's own routes", () => {
  it("starts a round, prints the trajectory with its eval losses, refuses what the RSI does not allow, and records the conclusion", async () => {
    const st = await new Studio().ready();
    const evalYaml = YAML.replace("max_steps: 30", "max_steps: 30\nval_size: 0.1\neval_strategy: steps\neval_steps: 10");
    expect((await st.launch("router-base-1", [0], evalYaml)).status).toBe(201);
    st.write("router-base-1", "trainer_log.jsonl", [logLine(10, 30, { loss: 1.2 }), logLine(10, 30, { eval_loss: 0.9 }), logLine(30, 30, { loss: 0.8 }), logLine(30, 30, { eval_loss: 0.85 })].join("\n") + "\n");
    st.machine.finish(st.machine.containerOf(path.join(st.runsRoot, "router-base-1"))!.name, 0);
    const { assist } = (await st.post("/assists", { kind: "rsi", run: "router-base-1", lang: "en" })).body;
    const env = sessionEnv(await studioServer(st));

    const round = await run(["rsi", "round", assist.id, "--lr", "2e-4", "--why", "The eval loss was still falling at the end."], env);
    expect(round.code).toBe(0);
    expect(round.out).toContain("Started router-rsi-1");
    expect(round.out).toContain("Round 1, learning_rate 0.0002, on GPU 0. Wait for it with: watch router-rsi-1 30");

    const status = await run(["rsi", "status", assist.id], env);
    expect(status.code).toBe(0);
    expect(status.out).toContain("Baseline: router-base-1 — learning_rate 0.0001, done");
    expect(status.out).toContain("eval loss (step: value): 10: 0.9000, 30: 0.8500");
    expect(status.out).toContain("Round 1: router-rsi-1 — learning_rate 0.0002, running");
    expect(status.out).toContain("why: The eval loss was still falling at the end.");

    const early = await run(["rsi", "round", assist.id, "--lr", "1.5e-4", "--why", "next"], env);
    expect(early.code).toBe(1);
    expect(early.err).toContain("Refused: The last round is still queued or running");
    expect((await run(["rsi", "round", assist.id, "--lr", "1.5e-4"], env)).code).toBe(2);

    const finish = await run(["rsi", "finish", assist.id, "--best", "router-base-1", "--summary", "The baseline stays best so far."], env);
    expect(finish.code).toBe(0);
    expect((await st.get(`/assists/${assist.id}/rsi`)).body.conclusion).toEqual({ best: "router-base-1", summary: "The baseline stays best so far." });
    expect(round.out + status.out + early.err + finish.out).not.toContain(TOKEN);
  });
});

