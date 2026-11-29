/**
 * The API beside the jobs: runs, settings, previews, metrics, deploy and the playground.
 *
 * - The bundled dataset becomes a run in one call, and asking again keeps it; a bundled run is
 *   never relabeled.
 * - Every refusal names a code, the reason and the next step; bad input is refused before
 *   anything runs.
 * - A preview shows the exact command and YAML a step would run and starts nothing.
 * - Tuning reads validation only: a validation evaluation runs on a copy of the run whose "test"
 *   outcomes are the validation outcomes, and `?split=val` never answers a test number.
 * - The Data tab's numbers come from the run's own files.
 * - The playground forwards through the gateway, counts every call against the live budget and
 *   refuses once it is spent.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Fetch } from "../workbenches/router_lab/lib/deploy.js";
import { lab, settle } from "./helpers.js";

async function bundled(l: ReturnType<typeof lab>) {
  await l.call("PUT", "/settings", { packageDir: l.packageDir, baseModelPath: l.root });
  return (await l.call("POST", "/runs", { from: "bundled" })).body.run;
}

/** A detached process writes its file a moment after it starts. */
async function readWhenThere(file: string): Promise<string> {
  for (let i = 0; i < 100 && !fs.existsSync(file); i++) await new Promise((resolve) => setTimeout(resolve, 20));
  return fs.readFileSync(file, "utf8");
}

function checkpoint(dir: string, name: string) {
  const ckpt = path.join(dir, "checkpoints", name);
  fs.mkdirSync(ckpt, { recursive: true });
  fs.writeFileSync(path.join(ckpt, "model.safetensors"), "");
}

describe("runs", () => {
  it("makes the bundled dataset a run once, and keeps it on a second call", async () => {
    const l = lab();
    const first = await bundled(l);
    expect(first).toMatchObject({ id: "bundled-v1", source: "bundled", ready: { dataset: true, outcomes: true } });
    fs.writeFileSync(path.join(first.dir, "marker"), "");
    const again = await l.call("POST", "/runs", { from: "bundled" });
    expect(again.status).toBe(201);
    expect(fs.existsSync(path.join(first.dir, "marker"))).toBe(true);
    expect((await l.call("GET", "/runs")).body.runs).toHaveLength(1);
  });

  it("refuses to relabel the bundled dataset", async () => {
    const l = lab();
    const run = await bundled(l);
    const res = await l.call("POST", `/runs/${run.id}/steps/answer`, {});
    expect(res.status).toBe(409);
    expect(res.body.error).toMatchObject({ code: "bundled_run" });
  });

  it("reads the Data tab's numbers from the run's files", async () => {
    const l = lab();
    const run = await bundled(l);
    const stats = (await l.call("GET", `/runs/${run.id}/stats`)).body;
    expect(stats.splits).toEqual({ train: 3, val: 2, test: 3, excluded: 0, unanswered: 0 });
    expect(stats.histogram.test).toEqual([1, 1, 1, 0]);
    expect(stats.gates).toEqual({ cheapMissStrongHit: 0.5, cheapAlwaysRight: 0.3, ok: true });
    expect(stats.spentCny).toBe(12.5);
    expect(stats.sources[0]).toMatchObject({ source: "math500", n: 5, cheapFirst: 0.6, strong: 1, labels: [0.2, 0.6, 0.2, 0] });
  });

  it("answers an unknown run with the call that creates it", async () => {
    const l = lab();
    const res = await l.call("GET", "/runs/nope/stats");
    expect(res.status).toBe(404);
    expect(res.body.error.code).toBe("no_run");
    expect(res.body.error.next).toContain("POST /runs");
  });
});

describe("input", () => {
  it("is refused with a code, a reason and a next step", async () => {
    const l = lab();
    const run = await bundled(l);
    const cases: [string, string, unknown, string][] = [
      ["POST", `/runs/${run.id}/steps/train`, { learningRate: 5 }, "invalid_number"],
      ["POST", `/runs/${run.id}/steps/train`, { method: "qlora" }, "invalid_choice"],
      ["POST", `/runs/${run.id}/steps/train`, { name: "Bad Name" }, "invalid_name"],
      ["POST", `/runs/${run.id}/steps/predict`, { checkpoint: "missing" }, "no_checkpoint"],
      ["POST", "/runs", { from: "new", id: "../escape" }, "invalid_name"],
      ["PUT", "/settings", { trainGpu: -1 }, "invalid_number"],
      ["PUT", "/settings", { tiers: { cheap: { keyFile: "relative/path" } } }, "invalid_path"],
      ["PUT", "/settings", { tiers: { strong: { reasoning_effort: "extreme" } } }, "invalid_reasoning"],
      ["PUT", "/settings", { tiers: { middle: {} } }, "unknown_setting"],
      ["PUT", "/settings", { apiPort: 18600 }, "port_clash"],
      ["PUT", "/settings", { secret: "x" }, "unknown_setting"],
      ["POST", "/playground/ask", { question: "" }, "invalid_text"],
    ];
    for (const [method, route, body, code] of cases) {
      const res = await l.call(method, route, body);
      expect([400, 404, 409], `${method} ${route}`).toContain(res.status);
      expect(res.body.error.code, `${method} ${route} ${JSON.stringify(body)}`).toBe(code);
      expect(res.body.error.message.length).toBeGreaterThan(0);
      expect(res.body.error.next.length).toBeGreaterThan(0);
    }
    expect(l.docker.calls.filter((c) => c[0] === "run")).toHaveLength(0);
  });

  it("answers an unknown route and a wrong method apart", async () => {
    const l = lab();
    expect((await l.call("GET", "/nope")).status).toBe(404);
    expect((await l.call("DELETE", "/settings")).status).toBe(405);
  });

  it("routes between hy4-flash without thinking and hy4 with thinking unless told otherwise", async () => {
    const l = lab();
    const body = (await l.call("GET", "/settings")).body;
    expect(body.settings.tiers.cheap).toMatchObject({ name: "hy4-flash", provider: "tokendance", model: "hy4-flash", reasoning_effort: "none", prices: { inputMiss: 0.25, inputHit: 0.01, output: 1 } });
    expect(body.settings.tiers.strong).toMatchObject({ name: "hy4", provider: "tokendance", model: "hy4", reasoning_effort: "default", prices: { inputMiss: 3, inputHit: 0.15, output: 9 } });
    expect(Object.keys(body.tierPresets)).toEqual(["tokendance", "deepseek"]);
    const changed = (await l.call("PUT", "/settings", { tiers: { strong: { reasoning_effort: "high" } } })).body.settings.tiers;
    expect(changed.strong).toMatchObject({ model: "hy4", reasoning_effort: "high" });
    expect(changed.cheap.reasoning_effort).toBe("none");
    expect((await l.call("PUT", "/settings", { tiers: { strong: null } })).body.settings.tiers.strong.reasoning_effort).toBe("default");
  });

  it("switches to the DeepSeek pair as a whole, one model at low and at high effort", async () => {
    const l = lab();
    const { tiers } = (await l.call("PUT", "/settings", { tiers: { preset: "deepseek" } })).body.settings;
    expect(tiers.cheap).toMatchObject({ name: "DeepSeek V4.1 Flash", provider: "deepseek", baseUrl: "https://api.deepseek.com", model: "deepseek-flash", reasoning_effort: "low" });
    expect(tiers.strong).toMatchObject({ model: "deepseek-flash", reasoning_effort: "high", prices: { inputMiss: 2, inputHit: 0.04, output: 8 } });
    expect((await l.call("PUT", "/settings", { tiers: { preset: "other" } })).body.error.code).toBe("invalid_preset");
  });

  it("saves settings and goes back to a default on null", async () => {
    const l = lab();
    const saved = await l.call("PUT", "/settings", { trainGpu: 1, serveGpu: 0, liveBudgetCny: 2 });
    expect(saved.body.settings).toMatchObject({ trainGpu: 1, serveGpu: 0, liveBudgetCny: 2 });
    const reset = await l.call("PUT", "/settings", { liveBudgetCny: null });
    expect(reset.body.settings.liveBudgetCny).toBe(5);
    expect((await l.reload().call("GET", "/settings")).body.settings.trainGpu).toBe(1);
  });
});

describe("a preview", () => {
  it("shows the docker line and the YAML, and starts nothing", async () => {
    const l = lab();
    const run = await bundled(l);
    const res = await l.call("POST", `/runs/${run.id}/steps/train/preview`, { learningRate: 2e-5, epochs: 5 });
    expect(res.status).toBe(200);
    expect(res.body.command).toMatch(/^docker run -d --name 'router-lab-train-bundled-v1-<job>' --gpus device=0 /);
    expect(res.body.files["train.yaml"]).toContain("learning_rate: 2.0e-5");
    expect(res.body.files["train.yaml"]).toContain("num_train_epochs: 5");
    expect(res.body.files["train.yaml"]).toContain("dataset: router_train");
    expect(res.body.files["train.yaml"]).toContain("eval_dataset: router_val");
    expect(l.docker.calls.filter((c) => c[0] === "run")).toHaveLength(0);
  });
});

describe("label balancing", () => {
  function skew(dir: string) {
    const train = ["0.00", "0.00", "0.00", "0.00", "0.33", "1.00"].map((output, i) => ({ id: `t${i}`, instruction: "Rate…", input: `q${i}`, output }));
    fs.writeFileSync(path.join(dir, "llamafactory", "router_train.json"), JSON.stringify(train));
  }
  const files = (dir: string) => fs.readdirSync(path.join(dir, "llamafactory")).sort();

  it("is off unless asked: the baseline only rewrites the answers for its binary target", async () => {
    const l = lab();
    const run = await bundled(l);
    skew(run.dir);
    const yaml = (await l.call("POST", `/runs/${run.id}/steps/train/preview`, {})).body.files["train.yaml"];
    expect(yaml).toMatch(/^dataset: router_train_binary1$/m);
    expect(yaml).not.toContain("oversample");
    const strings = (await l.call("POST", `/runs/${run.id}/steps/train/preview`, { target: "strings" })).body.files["train.yaml"];
    expect(strings).toMatch(/^dataset: router_train$/m);
  });

  it("previews how many rows each label gets repeated, and writes nothing", async () => {
    const l = lab();
    const run = await bundled(l);
    skew(run.dir);
    const before = files(run.dir);
    const res = await l.call("POST", `/runs/${run.id}/steps/train/preview`, { balance: "oversample", target: "strings" });
    expect(res.status).toBe(200);
    const yaml: string = res.body.files["train.yaml"];
    expect(yaml).toMatch(/^dataset: router_train_oversample_r100$/m);
    expect(yaml).toMatch(/^eval_dataset: router_val$/m);
    expect(yaml).toMatch(/^#\s+0\.00\s+4\s+\+0$/m);
    expect(yaml).toMatch(/^#\s+0\.33\s+1\s+\+3$/m);
    expect(yaml).toMatch(/^#\s+1\.00\s+1\s+\+3$/m);
    expect(yaml).toContain("6 -> 12 rows; validation and test unchanged");
    expect(files(run.dir)).toEqual(before);
  });

  it("trains on a balanced copy written into the run, with validation and test untouched", async () => {
    const l = lab();
    const run = await bundled(l);
    skew(run.dir);
    const lf = path.join(run.dir, "llamafactory");
    const val = fs.readFileSync(path.join(lf, "router_val.json"), "utf8");
    const test = fs.readFileSync(path.join(lf, "router_test.json"), "utf8");
    const res = await l.call("POST", `/runs/${run.id}/steps/train`, { balance: "oversample", balanceRatio: 0.5, target: "strings" });
    expect(res.status).toBe(202);
    expect(res.body.job.args).toMatchObject({ balance: "oversample", balanceRatio: 0.5, dataset: "router_train_oversample_r50", rows: 8, repeated: { "0.00": 0, "0.33": 1, "1.00": 1 } });
    const info = JSON.parse(fs.readFileSync(path.join(lf, "dataset_info.json"), "utf8"));
    expect(info.router_train_oversample_r50.file_name).toBe("router_train_oversample_r50.json");
    expect(JSON.parse(fs.readFileSync(path.join(lf, "router_train_oversample_r50.json"), "utf8"))).toHaveLength(8);
    expect(fs.readFileSync(path.join(lf, "router_val.json"), "utf8")).toBe(val);
    expect(fs.readFileSync(path.join(lf, "router_test.json"), "utf8")).toBe(test);
    const c = l.docker.only(`router-lab-train-${run.id}-${res.body.job.id}`);
    expect(fs.readFileSync(path.join(c.jobDir, "train.yaml"), "utf8")).toMatch(/^dataset: router_train_oversample_r50$/m);
  });

  it("refuses an unknown balance or a ratio out of range before anything runs", async () => {
    const l = lab();
    const run = await bundled(l);
    expect((await l.call("POST", `/runs/${run.id}/steps/train`, { balance: "undersample" })).body.error.code).toBe("invalid_choice");
    expect((await l.call("POST", `/runs/${run.id}/steps/train`, { balance: "oversample", balanceRatio: 0 })).body.error.code).toBe("invalid_number");
    expect(l.docker.calls.filter((c) => c[0] === "run")).toHaveLength(0);
  });
});

describe("evaluation", () => {
  it("tunes on validation alone: a validation run never sees a test outcome", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.setUv(`
run=""; out=""; prev=""
for a in "$@"; do [ "$prev" = "--run" ] && run="$a"; [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
mkdir -p "$(dirname "$out")"
n=$(wc -l < "$run/outcomes_test.jsonl" | tr -d ' ')
printf '{"name":"full-1","split":"test","n":%s,"threshold":0.4,"auc":0.8,"savings_pct":40,"policies":{}}\n' "$n" > "$out"
echo '{"event":"done","command":"evaluate","n":'"$n"'}'
`);
    checkpoint(run.dir, "full-1");
    fs.mkdirSync(path.join(run.dir, "predictions"), { recursive: true });
    fs.writeFileSync(path.join(run.dir, "predictions", "full-1.jsonl"), '{"id":"v1","score":0.5}\n');

    const val = await settle(l, (await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", tuneOnVal: true })).body.job.id);
    expect(val.status).toBe("succeeded");
    expect(val.args).toMatchObject({ split: "val", metrics: "full-1.val" });
    expect(val.result.n).toBe(2);

    const read = await l.call("GET", `/runs/${run.id}/metrics/full-1`, null, { split: "val" });
    expect(read.body).toMatchObject({ name: "full-1.val", split: "val", metrics: { n: 2, split: "val" } });
    const test = await l.call("GET", `/runs/${run.id}/metrics/full-1`, null, { split: "test" });
    expect(test.status).toBe(404);

    const final = await settle(l, (await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", split: "test", tuneOnVal: true })).body.job.id);
    expect(final.result.n).toBe(3);
    const argv = fs.readFileSync(path.join(l.root, "argv.log"), "utf8").trim().split("\n");
    // Tuned under the default accuracy floor: at most 1 point below always-strong on validation.
    expect(argv[0]).toContain("--tune-on val --max-acc-drop 0.01");
    expect(argv[0]).not.toContain(` --run ${run.dir} `);
    expect(argv[1]).toContain(` --run ${run.dir} `);
    expect((await l.call("GET", `/runs/${run.id}/metrics`)).body.metrics).toEqual(["full-1", "full-1.val"]);
  });

  it("evaluates the greedy readout apart from the expected-value one", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.setUv(`
out=""; prev=""
for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
mkdir -p "$(dirname "$out")"
echo '{"split":"test","n":2,"policies":{}}' > "$out"
echo '{"event":"done","command":"evaluate"}'
`);
    checkpoint(run.dir, "full-1");
    const missing = await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", readout: "generate" });
    expect(missing.body.error).toMatchObject({ code: "missing_predictions" });
    expect(missing.body.error.next).toContain('"mode":"generate"');

    fs.mkdirSync(path.join(run.dir, "predictions"), { recursive: true });
    fs.writeFileSync(path.join(run.dir, "predictions", "full-1.gen.jsonl"), '{"id":"v1","score":0,"split":"val"}\n');
    const job = await settle(l, (await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", readout: "generate" })).body.job.id);
    expect(job.args).toMatchObject({ readout: "generate", metrics: "full-1.gen.val" });
    expect(fs.readFileSync(path.join(l.root, "argv.log"), "utf8")).toContain(`--predictions ${path.join(run.dir, "predictions", "full-1.gen.jsonl")}`);
    expect((await l.call("GET", `/runs/${run.id}/metrics`)).body.metrics).toEqual(["full-1.gen.val"]);
  });

  it("returns the test operating curve with the validation-tuned point and a reference chosen on test", async () => {
    const l = lab();
    const run = await bundled(l);
    fs.mkdirSync(path.join(run.dir, "metrics"), { recursive: true });
    const metrics = {
      split: "test",
      n: 300,
      threshold: 0.3,
      threshold_from: "val",
      policies: { all_strong: { accuracy: 0.72, cost_cny: 10, strong_share: 1 }, routed: { accuracy: 0.7, cost_cny: 6, strong_share: 0.5 } },
      sweep: [
        { threshold: 0.6, accuracy: 0.65, cost_cny: 2 },
        { threshold: 0.4, accuracy: 0.72, cost_cny: 4 },
        { threshold: 0.2, accuracy: 0.73, cost_cny: 8 },
        { threshold: 0, accuracy: 0.72, cost_cny: 10 },
      ],
    };
    fs.writeFileSync(path.join(run.dir, "metrics", "full-1.json"), JSON.stringify(metrics));
    fs.writeFileSync(path.join(run.dir, "metrics", "full-1.val.json"), JSON.stringify({ ...metrics, split: "val" }));

    const { operating } = (await l.call("GET", `/runs/${run.id}/metrics/full-1`, null, { split: "test" })).body;
    expect(operating.tuned).toMatchObject({ threshold: 0.3, accuracy: 0.7, savingsPercent: 40 });
    // The cheapest threshold whose test accuracy reaches always strong's 72%: 0.4, saving 60%.
    expect(operating.reference).toMatchObject({ threshold: 0.4, accuracy: 0.72, savingsPercent: 60 });
    expect(operating.points.map((p: { threshold: number }) => p.threshold)).toEqual([0, 0.2, 0.4, 0.6]);
    // Validation numbers carry no test-chosen point.
    expect((await l.call("GET", `/runs/${run.id}/metrics/full-1`, null, { split: "val" })).body.operating).toBeNull();
  });

  it("tells the grid's thresholds from the scores' own in the curve", async () => {
    const l = lab();
    const run = await bundled(l);
    fs.mkdirSync(path.join(run.dir, "metrics"), { recursive: true });
    const sweep = [
      { threshold: 0.35, on_grid: true, accuracy: 0.7, cost_cny: 5 },
      { threshold: 0.371234, on_grid: false, accuracy: 0.69, cost_cny: 4.5 },
    ];
    fs.writeFileSync(path.join(run.dir, "metrics", "full-1.json"), JSON.stringify({ split: "test", policies: {}, sweep }));
    // An older file has only the grid and no flag.
    fs.writeFileSync(path.join(run.dir, "metrics", "full-2.json"), JSON.stringify({ split: "test", policies: {}, sweep: [{ threshold: 0.35, accuracy: 0.7, cost_cny: 5 }] }));
    const flags = async (name: string) =>
      (await l.call("GET", `/runs/${run.id}/metrics/${name}`, null, { split: "test" })).body.summary.sweep.map((p: { threshold: number; onGrid: boolean }) => [p.threshold, p.onGrid]);
    expect(await flags("full-1")).toEqual([
      [0.35, true],
      [0.371234, false],
    ]);
    expect(await flags("full-2")).toEqual([[0.35, true]]);
  });

  it("returns the scores binned per label beside the metrics", async () => {
    const l = lab();
    const run = await bundled(l);
    fs.mkdirSync(path.join(run.dir, "predictions"), { recursive: true });
    fs.mkdirSync(path.join(run.dir, "metrics"), { recursive: true });
    // Test labels in the bundled fixture: x1 0.00, x2 0.33, x3 0.67.
    const preds = [
      { id: "v1", score: 0.9, split: "val" },
      { id: "x1", score: 0.04, split: "test" },
      { id: "x2", score: 0.45, split: "test" },
      { id: "x3", score: 0.95, split: "test" },
    ];
    fs.writeFileSync(path.join(run.dir, "predictions", "full-1.jsonl"), preds.map((p) => JSON.stringify(p)).join("\n") + "\n");
    fs.writeFileSync(path.join(run.dir, "metrics", "full-1.t0.40.json"), JSON.stringify({ split: "test", n: 3, threshold: 0.4, policies: {} }));

    const read = (await l.call("GET", `/runs/${run.id}/metrics/full-1.t0.40`, null, { split: "test" })).body;
    const row = (label: string) => read.histogram.labels.find((h: { label: string }) => h.label === label);
    expect(read.histogram.bins).toBe(10);
    expect(row("0.00")).toMatchObject({ n: 1, counts: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
    expect(row("0.33").counts[4]).toBe(1);
    expect(row("0.67").counts[9]).toBe(1);
    expect(row("1.00").n).toBe(0);
  });

  it("tunes under another accuracy drop only when asked, and keeps its metrics apart", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.setUv(`
out=""; prev=""
for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
mkdir -p "$(dirname "$out")"
printf '{"split":"test","n":2,"threshold":0,"threshold_from":"val","policies":{},"tuning":{"on":"val","max_acc_drop":0.02,"rule":"no threshold kept accuracy; highest accuracy"}}\n' > "$out"
echo '{"event":"done","command":"evaluate"}'
`);
    checkpoint(run.dir, "full-1");
    fs.mkdirSync(path.join(run.dir, "predictions"), { recursive: true });
    fs.writeFileSync(path.join(run.dir, "predictions", "full-1.jsonl"), '{"id":"v1","score":0.5}\n');

    const job = await settle(l, (await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", tuneOnVal: true, maxAccDrop: 0.02 })).body.job.id);
    expect(job.args).toMatchObject({ maxAccDrop: 0.02, metrics: "full-1.d2.0.val" });
    expect(fs.readFileSync(path.join(l.root, "argv.log"), "utf8")).toContain("--max-acc-drop 0.02");
    const read = await l.call("GET", `/runs/${run.id}/metrics/full-1.d2.0`, null, { split: "val" });
    expect(read.body.summary).toMatchObject({ thresholdFrom: "val", maxAccDrop: 0.02, tuningFallback: true });

    fs.rmSync(path.join(l.root, "argv.log"));
    await settle(l, (await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", threshold: 0.4 })).body.job.id);
    expect(fs.readFileSync(path.join(l.root, "argv.log"), "utf8")).not.toContain("--max-acc-drop");
    expect((await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1", tuneOnVal: true, maxAccDrop: 2 })).body.error.code).toBe("invalid_number");
  });

  it("needs predictions before it evaluates", async () => {
    const l = lab();
    const run = await bundled(l);
    await l.setUv("exit 0");
    checkpoint(run.dir, "full-1");
    const res = await l.call("POST", `/runs/${run.id}/steps/evaluate`, { checkpoint: "full-1" });
    expect(res.status).toBe(409);
    expect(res.body.error).toMatchObject({ code: "missing_predictions" });
    expect(res.body.error.next).toContain("steps/predict");
  });
});

describe("the environment", () => {
  it("explains a missing image on a Blackwell GPU and builds it from the package's Dockerfile", async () => {
    const l = lab();
    l.docker.imagePresent = false;
    fs.mkdirSync(path.join(l.packageDir, "docker"), { recursive: true });
    fs.writeFileSync(path.join(l.packageDir, "docker", "Dockerfile"), "FROM hiyouga/llamafactory:latest\n");
    await l.setUv("exit 0");
    const res = await l.call("GET", "/doctor");
    expect(res.body.ok).toBe(false);
    expect(res.body.checks.image).toMatchObject({ ok: false, ref: "llamafactory:router-lab" });
    expect(res.body.checks.image.fix).toContain("POST /image/build");

    await l.call("PUT", "/settings", { downloadProxy: "http://127.0.0.1:7890" });
    const build = await l.call("POST", "/image/build");
    expect(build.status).toBe(202);
    expect(build.body.job).toMatchObject({ kind: "image", runtime: "process" });
    expect((await settle(l, build.body.job.id)).status).toBe("succeeded");
    const argv = fs.readFileSync(path.join(l.root, "docker-argv.log"), "utf8");
    expect(argv).toContain("build -t llamafactory:router-lab --build-arg BASE_IMAGE=hiyouga/llamafactory:latest --network host --build-arg HTTPS_PROXY=http://127.0.0.1:7890");
    expect(argv.trim().endsWith(path.join(l.packageDir, "docker"))).toBe(true);
  });
});

describe("deploy and the playground", () => {
  function gateway(costs: { cost: number; ifStrong: number }) {
    const seen: string[] = [];
    const fetcher: Fetch = async (url, init) => {
      seen.push(url);
      const ok = (body: unknown) => ({ ok: true, status: 200, headers: { get: () => null }, text: async () => JSON.stringify(body) });
      if (url.includes(":18601/v1/chat/completions")) return ok({ choices: [{ message: { content: "0" } }] });
      if (url.endsWith("/v1/chat/completions"))
        return ok({
          choices: [{ message: { content: `echo: ${JSON.parse(init?.body ?? "{}").messages[0].content}` } }],
          usage: { prompt_tokens: 40, completion_tokens: 900, completion_tokens_details: { reasoning_tokens: 850 } },
          router: { score: 0.8, model: "hy4", threshold: 0.5, cost_cny: costs.cost, cost_if_strong_cny: costs.ifStrong },
        });
      if (url.endsWith("/v1/router/stats")) return ok({ requests: 1, spend_cny: costs.cost, spend_if_all_strong_cny: costs.ifStrong });
      return ok({ ok: true });
    };
    return { fetcher, seen };
  }

  it("starts the router's API on the serve GPU and the gateway, and stops both", async () => {
    const { fetcher, seen } = gateway({ cost: 0.01, ifStrong: 0.01 });
    const l = lab({ fetch: fetcher });
    const run = await bundled(l);
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "k", { mode: 0o600 });
    await l.setUv("sleep 30");
    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } }, serveGpu: 1 });
    checkpoint(run.dir, "full-1");

    const res = await l.call("POST", "/deploy", { run: run.id, checkpoint: "full-1", threshold: 0.4 });
    expect(res.status).toBe(202);
    expect(res.body).toMatchObject({ ready: true, url: "http://127.0.0.1:18600", deploy: { checkpoint: "full-1", threshold: 0.4 } });
    // Ready only after the router model answered one warm-up request in the router's prompt shape.
    expect(res.body.deploy.warmedAt).toEqual(expect.any(String));
    expect(seen).toContain("http://127.0.0.1:18601/v1/chat/completions");
    const api = l.docker.only("router-lab-api");
    expect(api.argv).toEqual(expect.arrayContaining(["--gpus", "device=1", "-p", "127.0.0.1:18601:8000"]));
    // The router's server is the scorer: the expected value over the labels, in the OpenAI shape.
    expect(api.argv.join(" ")).toContain("python /work/job/score.py serve --config /work/job/score.json");
    expect(JSON.parse(fs.readFileSync(path.join(api.jobDir, "score.json"), "utf8"))).toMatchObject({
      model: { model_name_or_path: "/work/run/checkpoints/full-1", finetuning_type: "full" },
      port: 8000,
    });
    const argv = await readWhenThere(path.join(l.root, "argv.log"));
    expect(argv).toContain(
      `router-lab serve --port 18600 --router-url http://127.0.0.1:18601/v1 --key-file tokendance=${keyFile} --base-url tokendance=https://tokendance.space/gateway/v1 --threshold 0.4 --cheap-model tokendance/hy4-flash@none --strong-model tokendance/hy4`,
    );

    expect((await l.call("POST", "/deploy", { run: run.id, checkpoint: "full-1" })).body.error.code).toBe("deployed");
    const stopped = await l.call("POST", "/deploy/stop");
    expect(stopped.body.deploy).toBeNull();
    expect(l.docker.containers.size).toBe(0);
  });

  it("answers a question with the router's facts and refuses once the live budget is spent", async () => {
    const { fetcher } = gateway({ cost: 0.6, ifStrong: 0.9 });
    const l = lab({ fetch: fetcher });
    const run = await bundled(l);
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "k", { mode: 0o600 });
    await l.setUv("sleep 30");
    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } }, liveBudgetCny: 1 });
    checkpoint(run.dir, "full-1");
    await l.call("POST", "/deploy", { run: run.id, checkpoint: "full-1" });

    const first = await l.call("POST", "/playground/ask", { question: "What is 2 + 2?" });
    // The tier comes from the gateway's own rule: above the threshold is the strong tier.
    expect(first.body).toMatchObject({ answer: "echo: What is 2 + 2?", score: 0.8, tier: "strong", costCny: 0.6, costIfStrongCny: 0.9, reasoningTokens: 850 });
    expect(first.body.live).toMatchObject({ spentCny: 0.6, requests: 1, budgetCny: 1 });
    await l.call("POST", "/playground/ask", { question: "Again?" });
    const third = await l.call("POST", "/playground/ask", { question: "And again?" });
    expect(third.status).toBe(409);
    expect(third.body.error.code).toBe("live_budget");
    await l.call("POST", "/deploy/stop");
  });

  it("estimates a cheap answer's strong cost by the labels' ratio only between two efforts of one model", async () => {
    const { fetcher } = gateway({ cost: 0.01, ifStrong: 0.01 });
    const l = lab({ fetch: fetcher });
    const run = await bundled(l);
    const keyFile = path.join(l.root, "key");
    fs.writeFileSync(keyFile, "k", { mode: 0o600 });
    const stats = JSON.parse(fs.readFileSync(path.join(run.dir, "stats.json"), "utf8"));
    fs.writeFileSync(path.join(run.dir, "stats.json"), JSON.stringify({ ...stats, strong_to_cheap_cost_ratio: 1.2 }));
    await l.setUv("sleep 30");
    checkpoint(run.dir, "full-1");
    const serveLine = async () => {
      const lines = (await readWhenThere(path.join(l.root, "argv.log"))).trim().split("\n");
      return lines[lines.length - 1]!;
    };

    await l.call("PUT", "/settings", { tiers: { cheap: { keyFile }, strong: { keyFile } } });
    await l.call("POST", "/deploy", { run: run.id, checkpoint: "full-1" });
    expect(await serveLine()).not.toContain("--strong-cost-ratio");
    await l.call("POST", "/deploy/stop");
    fs.rmSync(path.join(l.root, "argv.log"));

    await l.call("PUT", "/settings", { tiers: { preset: "deepseek", cheap: { keyFile }, strong: { keyFile } } });
    await l.call("POST", "/deploy", { run: run.id, checkpoint: "full-1" });
    expect(await serveLine()).toContain("--cheap-model deepseek/deepseek-flash@low --strong-model deepseek/deepseek-flash@high --strong-cost-ratio 1.2");
    await l.call("POST", "/deploy/stop");
  });

  it("refuses a question before anything is deployed", async () => {
    const l = lab();
    const res = await l.call("POST", "/playground/ask", { question: "hi" });
    expect(res.body.error.code).toBe("not_deployed");
  });
});
