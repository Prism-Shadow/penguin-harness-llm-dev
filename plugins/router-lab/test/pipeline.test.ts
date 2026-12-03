/**
 * The workbench through the real pipeline CLI (`uv run --project pipeline router-lab …`), on a
 * small run with recorded answers, so nothing calls a model:
 *
 * - label turns the answers into splits, LlamaFactory files and outcomes, and its stats reach the
 *   Data tab's numbers;
 * - a validation evaluation reports validation numbers only, and the test evaluation the test
 *   split, both from the same predictions file;
 * - a live replay skips a question the gateway does not answer, logs its request id, the upstream
 *   status and whose fault it was, and goes on.
 *
 * Runs when uv and the pipeline package are present (skipped otherwise). The pipeline's venv is
 * built once in ROUTER_LAB_TEST_CACHE when that is set; ROUTER_LAB_TEST_PROXY is passed to uv as
 * the download proxy.
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { lab, settle } from "./helpers.js";

const pkg = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pipeline = path.join(pkg, "pipeline", "pyproject.toml");
const uv = [process.env.UV, path.join(os.homedir(), ".local", "bin", "uv")].find((p) => p && fs.existsSync(p));
const ready = fs.existsSync(pipeline) && uv !== undefined;

const SOURCES = ["supergpqa", "math500"];

/** 40 multiple-choice items; the cheap tier gets item i right `i % 4` times of 3, the strong tier all but every 6th. */
function writeRun(dir: string): void {
  const candidates: string[] = [];
  const answers: string[] = [];
  for (let i = 0; i < 40; i++) {
    const id = `item-${i}`;
    candidates.push(
      JSON.stringify({ id, source: SOURCES[i % 2], subject: "test", question: `Question ${i}?`, choices: ["one", "two", "three", "four"], answer: "B", answer_type: "mc", license: "test" }),
    );
    // The pipeline's answer rows for the default tiers: hy4-flash without thinking, hy4 thinking.
    const call = (tier: "cheap" | "strong", sample: number, right: boolean) =>
      JSON.stringify({
        id,
        provider: "tokendance",
        model: tier === "cheap" ? "hy4-flash" : "hy4",
        mode: tier === "cheap" ? "none" : "default",
        sample,
        final_answer: right ? "B" : "C",
        correct: right,
        usage: { prompt_tokens: 100, completion_tokens: tier === "strong" ? 400 : 20, cached_tokens: 0, reasoning_tokens: tier === "strong" ? 380 : 0 },
        cost_cny: tier === "strong" ? 0.0039 : 0.000045,
        latency_ms: 10,
        finish_reason: "stop",
        attempts: 1,
        max_tokens: 16384,
      });
    const cheapRight = Math.min(3, i % 4);
    for (let s = 0; s < 3; s++) answers.push(call("cheap", s, s < cheapRight));
    answers.push(call("strong", 0, i % 6 !== 0));
  }
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "candidates.jsonl"), candidates.join("\n") + "\n");
  fs.writeFileSync(path.join(dir, "answers.jsonl"), answers.join("\n") + "\n");
}

/** Starts a step and answers its job id, or fails with the refusal. */
async function start(l: ReturnType<typeof lab>, route: string, body: unknown): Promise<string> {
  const res = await l.call("POST", route, body);
  if (res.status !== 202) throw new Error(`${route}: ${res.status} ${JSON.stringify(res.body)}`);
  return res.body.job.id;
}

describe.skipIf(!ready)("the workbench over the real pipeline", () => {
  it("labels recorded answers, then evaluates validation and test apart", async () => {
    const l = lab();
    const cache = process.env.ROUTER_LAB_TEST_CACHE;
    await l.call("PUT", "/settings", {
      uvPath: uv,
      packageDir: pkg,
      ...(process.env.ROUTER_LAB_TEST_PROXY ? { downloadProxy: process.env.ROUTER_LAB_TEST_PROXY } : {}),
    });
    if (cache) fs.symlinkSync(cache, path.join(l.cacheDir, "venv"));
    const run = (await l.call("POST", "/runs", { from: "new", id: "pipe" })).body.run;
    writeRun(run.dir);

    const label = await settle(l, await start(l, "/runs/pipe/steps/label", { testSize: 10, valFrac: 0.25 }), 300_000);
    expect(label.status, JSON.stringify(label.error)).toBe("succeeded");
    expect(label.result.splits.test).toBe(10);
    const stats = (await l.call("GET", "/runs/pipe/stats")).body;
    expect(stats.splits.test).toBe(10);
    expect(stats.sources.map((s: { source: string }) => s.source).sort()).toEqual([...SOURCES].sort());

    // A checkpoint whose scores are the labels themselves.
    fs.mkdirSync(path.join(run.dir, "checkpoints", "labels"), { recursive: true });
    fs.writeFileSync(path.join(run.dir, "checkpoints", "labels", "model.safetensors"), "");
    const labeled = fs.readFileSync(path.join(run.dir, "labeled.jsonl"), "utf8").trim().split("\n").map((r) => JSON.parse(r));
    fs.mkdirSync(path.join(run.dir, "predictions"), { recursive: true });
    fs.writeFileSync(
      path.join(run.dir, "predictions", "labels.jsonl"),
      labeled.filter((r) => r.split === "val" || r.split === "test").map((r) => JSON.stringify({ id: r.id, score: r.difficulty ?? 1 })).join("\n") + "\n",
    );

    const val = await settle(l, await start(l, "/runs/pipe/steps/evaluate", { checkpoint: "labels", tuneOnVal: true }), 120_000);
    expect(val.status, JSON.stringify(val.error)).toBe("succeeded");
    const valMetrics = (await l.call("GET", "/runs/pipe/metrics/labels", null, { split: "val" })).body.metrics;
    expect(valMetrics.split).toBe("val");
    expect(valMetrics.n).toBe(labeled.filter((r) => r.split === "val").length);

    const test = await settle(l, await start(l, "/runs/pipe/steps/evaluate", { checkpoint: "labels", split: "test", tuneOnVal: true }), 120_000);
    expect(test.status).toBe("succeeded");
    const testRead = (await l.call("GET", "/runs/pipe/metrics/labels", null, { split: "test" })).body;
    const testMetrics = testRead.metrics;
    expect(testMetrics.n).toBe(10);
    expect(testMetrics.threshold).toBe(valMetrics.threshold);
    // The summary names every policy by tier, whatever the pipeline called them.
    expect(Object.keys(testRead.summary.policies).sort()).toEqual(["cheap", "oracle", "random", "routed", "strong"]);
    expect(testRead.summary.policies.oracle.costCny).toBeLessThanOrEqual(testRead.summary.policies.strong.costCny);

    // A gateway whose upstream does not answer the first question (the gateway times it out), whose
    // provider refuses the second with its own 429, and which answers the third.
    let calls = 0;
    const requestIds: string[] = [];
    const gateway = http.createServer((req, res) => {
      requestIds.push(String(req.headers["x-request-id"] ?? ""));
      req.resume();
      req.on("end", () => {
        calls++;
        if (calls === 1) {
          res
            .writeHead(502, { "content-type": "application/json", "x-router-tier": "strong" })
            .end('{"error":{"message":"upstream unreachable: ReadTimeout","type":"router_lab_error"}}');
          return;
        }
        if (calls === 2) {
          res
            .writeHead(429, { "content-type": "application/json", "x-router-tier": "strong" })
            .end('{"error":{"message":"rate limited","type":"rate_limit_error","code":"rate_limit"}}');
          return;
        }
        res.writeHead(200, { "content-type": "application/json" }).end(
          JSON.stringify({
            choices: [{ message: { role: "assistant", content: "Answer: B" } }],
            usage: { prompt_tokens: 50, completion_tokens: 5 },
            router: { score: 0.2, tier: "cheap", threshold: 0.5, cost_cny: 0.0001, cost_if_strong_cny: 0.001 },
          }),
        );
      });
    });
    await new Promise<void>((resolve) => gateway.listen(0, "127.0.0.1", resolve));
    const port = (gateway.address() as AddressInfo).port;
    try {
      const lines = await new Promise<string[]>((resolve, reject) => {
        const child = spawn(
          uv!,
          ["run", "--project", path.dirname(pipeline), "--frozen", "python", path.join(pkg, "tools", "replay.py"), "--run", run.dir, "--gateway", `http://127.0.0.1:${port}`, "--n", "3", "--budget-cny", "1", "--price-in", "3", "--price-out", "9"],
          { env: { ...process.env, UV_PROJECT_ENVIRONMENT: path.join(l.cacheDir, "venv"), NO_PROXY: "127.0.0.1,localhost", no_proxy: "127.0.0.1,localhost" } },
        );
        let out = "";
        child.stdout.on("data", (d: Buffer) => (out += d.toString()));
        child.on("error", reject);
        child.on("close", () => resolve(out.trim().split("\n").filter((x) => x.startsWith("{"))));
      });
      const done = lines.map((x) => JSON.parse(x)).find((e) => e.event === "done");
      expect(done, lines.join("\n")).toBeDefined();
      expect(done).toMatchObject({ n: 1, requested: 3, failed: 2, stopped: null });
      expect(done.failures[0]).toMatchObject({
        request_id: requestIds[0],
        gateway_status: 502,
        upstream_status: "no response (ReadTimeout)",
        fault: "upstream",
        tier: "strong",
      });
      expect(done.failures[0].request_id).toMatch(/^replay-[0-9a-f]{16}$/);
      expect(done.failures[1]).toMatchObject({ request_id: requestIds[1], gateway_status: 429, upstream_status: 429, fault: "upstream", code: "rate_limit" });
      expect(calls).toBe(3);
    } finally {
      gateway.close();
    }
  }, 600_000);
});
