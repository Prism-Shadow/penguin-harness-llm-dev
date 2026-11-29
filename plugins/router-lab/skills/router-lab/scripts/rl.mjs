#!/usr/bin/env node
// Calls the Router Lab workbench's API from inside a PenguinHarness Session, with the Session's
// injected server URL, token, Project and Agent. The token goes in a header only and is never
// printed. Output is the JSON answer, pretty-printed; the exit code is 0 on a 2xx answer.
//
//   node rl.mjs GET /overview
//   node rl.mjs POST /runs '{"from":"bundled"}'
//   node rl.mjs wait <jobId> [maxMinutes]     polls until the job ends, one progress line a poll
//
// Set RL_AGENT to reach another Agent's workbench, RL_WORKBENCH for another workbench id.
import http from "node:http";
import https from "node:https";

const { PENGUIN_API_URL: base, PENGUIN_API_TOKEN: token, PENGUIN_PROJECT_ID: project } = process.env;
const agent = process.env.RL_AGENT ?? process.env.PENGUIN_AGENT_ID;
const workbench = process.env.RL_WORKBENCH ?? "router_lab";
if (!base || !token || !project || !agent) {
  console.error("rl.mjs runs inside a PenguinHarness Session: it needs PENGUIN_API_URL, PENGUIN_API_TOKEN, PENGUIN_PROJECT_ID and PENGUIN_AGENT_ID.");
  process.exit(2);
}
const prefix = `/api/projects/${encodeURIComponent(project)}/agents/${encodeURIComponent(agent)}/workbenches/${encodeURIComponent(workbench)}/api`;

function call(method, route, body) {
  const url = new URL(prefix + route, base);
  const payload = body === undefined ? undefined : Buffer.from(typeof body === "string" ? body : JSON.stringify(body));
  return new Promise((resolve, reject) => {
    // Straight to the injected server: a shell proxy must not carry loopback requests.
    const req = (url.protocol === "https:" ? https : http).request(
      url,
      {
        method,
        headers: {
          authorization: `Bearer ${token}`,
          ...(payload ? { "content-type": "application/json", "content-length": payload.length } : {}),
        },
        // Longer than the workbench's own limit on a playground question (5 minutes): a hard
        // question through the strong tier's thinking can take minutes, and the answer must come
        // back through the workbench, which counts it against the live-test budget.
        timeout: 360000,
      },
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
    if (payload) req.write(payload);
    req.end();
  });
}

const redact = (text) => text.replaceAll(token, "[redacted]");

async function wait(id, maxMinutes) {
  const until = Date.now() + maxMinutes * 60000;
  let last = "";
  for (;;) {
    const { status, json } = await call("GET", `/jobs/${encodeURIComponent(id)}/wait?timeout=30`);
    if (status !== 200) {
      console.log(JSON.stringify(json, null, 2));
      return 1;
    }
    const job = json.job;
    const p = job.progress ?? {};
    const train = job.train;
    const line = [
      job.status,
      p.done !== undefined && p.total !== undefined ? `${p.done}/${p.total}` : "",
      train?.percentage != null ? `${Math.round(train.percentage)}%` : "",
      train?.points?.length ? `loss ${train.points.filter((x) => x.loss !== null).at(-1)?.loss ?? "?"}` : "",
      job.spentCny != null ? `spent ¥${job.spentCny.toFixed(3)}` : "",
    ]
      .filter(Boolean)
      .join(" · ");
    if (line !== last) console.log(`${new Date().toISOString().slice(11, 19)} ${job.kind} ${job.id}: ${line}`);
    last = line;
    if (job.terminal) {
      console.log(JSON.stringify({ id: job.id, kind: job.kind, status: job.status, error: job.error ?? null, result: job.result ?? null }, null, 2));
      return job.status === "succeeded" ? 0 : 1;
    }
    if (Date.now() > until) {
      console.log(`still ${job.status} after ${maxMinutes} min; run wait again to keep waiting`);
      return 3;
    }
  }
}

const [method, route, body] = process.argv.slice(2);
try {
  if (method === "wait") process.exitCode = await wait(route, Number(body ?? 60));
  else if (!method || !route) {
    console.error("usage: node rl.mjs <GET|POST|PUT> <route> [json body] | node rl.mjs wait <jobId> [maxMinutes]");
    process.exitCode = 2;
  } else {
    const { status, json } = await call(method.toUpperCase(), route, body);
    console.log(redact(JSON.stringify(json, null, 2)));
    process.exitCode = status >= 200 && status < 300 ? 0 : 1;
  }
} catch (error) {
  console.error(redact(error instanceof Error ? error.message : String(error)));
  process.exitCode = 1;
}
