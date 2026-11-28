---
name: router-lab
description: Drive the Router Lab workbench end to end — train Qwen3.5-0.8B with LlamaFactory into a difficulty router (question in, a score in [0, 1] out; above the threshold goes to hy4, the rest to hy4-flash), improve it on the validation split, evaluate it once on test, deploy it and report the cost savings against all-hy4. Use whenever the user asks to train, improve, evaluate, deploy or test the router, or to build its dataset.
version: 2026.11.28.1
---

# Router Lab

The Router Lab workbench (id `router_lab`) belongs to this Agent. It runs every step as a job — a Docker container with LlamaFactory for train, predict and the router's API, a detached process of the pipeline CLI for the rest — and answers one JSON API. You drive that API; you never run `docker`, `llamafactory-cli` or the pipeline yourself, and you never read or print the TokenDance key (the workbench passes only its file's path to the pipeline).

## How to call the API

Use the helper that ships with this Skill. It reads this Session's injected server URL, token, Project and Agent, sends the token in a header only and prints the JSON answer:

```bash
RL="node <this skill directory>/scripts/rl.mjs"
$RL GET /doctor                                   # environment check; every check must be ok
$RL POST /runs '{"from":"bundled"}'               # a JSON body is the third argument
$RL wait <jobId> 90                               # polls until the job ends (90 minutes at most)
```

`wait` prints one line whenever the job's progress changes and, at the end, `{id, kind, status, error, result}`; its exit code is 0 only when the job succeeded. If it says `still running`, run it again. Never loop on `sleep` yourself.

Every refusal is `{"error": {"code", "message", "next"}}` with a 4xx status. Do what `next` says; it is written for you.

## Jobs

A job is `{id, kind, run, status, startedAt, endedAt?, args, error?, progress, result, spentCny, logTail}`.

| status | meaning |
| --- | --- |
| `running` | the container or process is alive |
| `succeeded` | it exited 0; `result` holds the pipeline's final `done` event |
| `failed` | it exited non-zero; `error.message` is the reason, `error.next` the fix |
| `aborted` | stopped through `POST /jobs/<id>/abort` |
| `lost` | it vanished without an exit code (machine restart); start the step again — finished work is kept |

Kinds: `collect`, `answer`, `label` (dataset), `train`, `predict`, `evaluate`, `api` (the router model's server), `serve` (the gateway), `replay` (live test questions). One job of a kind runs per run, and one GPU job per GPU: a second one is refused with `gpu_busy` or `job_running` — wait for the first.

## Routes

All paths are relative to the workbench's API; `<run>` is a dataset id such as `bundled-v1`.

| Route | Body | Answers |
| --- | --- | --- |
| `GET /doctor` | | `{ok, checks}`: Docker, the GPUs, the image, the base model, the key file, uv, the package; a failing check has a `fix` |
| `POST /image/build` | | `{job}`: builds the LlamaFactory image from the plugin's Dockerfile (about 4 minutes) |
| `GET /overview` | | settings, runs, recent jobs, the deployment, live spend, which job holds each GPU |
| `GET /settings`, `PUT /settings` | `{field: value}` (null resets one) | `{settings, defaults, saved}` |
| `GET /runs`, `POST /runs` | `{"from":"bundled"}` or `{"from":"new","id","size":1500,"seed":0,"mix"?}` | `{run}` |
| `GET /runs/<run>` | | `{run, stats}` |
| `GET /runs/<run>/stats` | | split sizes, label histogram, per-source table, `gates`, spend |
| `POST /runs/<run>/steps/collect` | `{size?, seed?, mix?}` | `{job}` |
| `POST /runs/<run>/steps/answer` | `{"mode":"pilot"}` (150 items) or `{"mode":"full"}`, `budgetCny?` | `{job}` |
| `POST /runs/<run>/steps/label` | `{valFrac?, testSize?, seed?}` | `{job}` |
| `POST /runs/<run>/steps/train` | see *Training* | `{job}`; the checkpoint is `job.args.name` |
| `POST /runs/<run>/steps/train/preview` | same body | `{command, files}`: the docker line and the YAML, nothing started |
| `GET /runs/<run>/checkpoints` | | `{checkpoints: [{name, method, status, args, finalLoss, complete, predictions, metrics}]}` |
| `POST /runs/<run>/steps/predict` | `{"checkpoint"}` | `{job}`: predicts validation and test |
| `POST /runs/<run>/steps/evaluate` | `{"checkpoint","split":"val","tuneOnVal":true}`; `"threshold":0.4` instead of `tuneOnVal` fixes it; `"split":"test"` for the one test evaluation | `{job}` |
| `GET /runs/<run>/metrics` | | `{metrics: [names]}`: `<checkpoint>.val` and `<checkpoint>`, with `.t0.40` before `.val` for a fixed threshold |
| `GET /runs/<run>/metrics/<checkpoint>?split=val` | | the validation metrics — what you tune on (`<checkpoint>.t0.40?split=val` for a fixed threshold) |
| `GET /runs/<run>/metrics/<checkpoint>?split=test` | | the test metrics — read once, at the end |
| `GET /jobs?run=&kind=&status=`, `GET /jobs/<id>` | | `{jobs}`, `{job}` (a train job adds `train: {points, percentage, remaining}`) |
| `GET /jobs/<id>/wait?timeout=30` | | holds up to 30 s, then `{job}` |
| `GET /jobs/<id>/logs?cursor=-4000` | | `{text, cursor}`: the last 4000 bytes; pass `cursor` back for more |
| `POST /jobs/<id>/abort` | | `{job}` |
| `POST /deploy` | `{"run","checkpoint","threshold"}` | starts the `api` and `serve` jobs |
| `GET /deploy` | | `{ready, health, url, stats, live}`; `ready` once both servers answer and the router model has answered a warm-up request (the first one takes about 20 s) |
| `POST /deploy/stop` | | stops both |
| `POST /playground/ask` | `{"question"}` | `{answer, score, model, threshold, latencyMs, costCny, costIfHy4Cny, live}` |
| `POST /playground/replay` | `{"n":10}` | `{job}`: `n` test questions live through the gateway |

## The loop

**The test split is never used for tuning.** Every decision — which change to try, which threshold, which checkpoint to keep — is made on the validation split (`?split=val`). You read test metrics once, for the checkpoint you finally chose, and you never retrain after reading them.

1. **Check.** `GET /doctor`. If the image check fails, `POST /image/build` and `wait` for it. For any other failing check, tell the user its `fix` and stop; do not work around it.
2. **Data.**
   - *Bundled* (the default, costs nothing): `POST /runs {"from":"bundled"}` → run `bundled-v1`. Never relabel it.
   - *A new dataset*, only when the user asks: `POST /runs {"from":"new","id":…}`, then `collect`, then `answer {"mode":"pilot"}`, then `label`, and read `GET /runs/<run>/stats`: `gates.ok` must be true (flash wrong at least once while hy4 right ≥ 25%, flash always right ≤ 65%). If it is false, stop and report the gate numbers. Otherwise `answer {"mode":"full"}` (it stops before crossing the labeling budget) and `label` again.
3. **Baseline.** `POST /runs/<run>/steps/train {"method":"full"}` — the defaults are the baseline: learning rate 1e-5, 3 epochs, batch 16, cutoff 2048, cosine, warmup 0.1. `wait` for it, then `predict` the checkpoint, `wait`, then `evaluate {"checkpoint","split":"val","tuneOnVal":true}`, `wait`.
4. **Read validation.** `GET /runs/<run>/metrics/<checkpoint>?split=val`. The fields: `threshold` (tuned on validation: the cheapest threshold whose accuracy is at least all-hy4's), `policies.routed.accuracy`, `policies.all_hy4.accuracy`, `policies.all_flash.accuracy`, `savings_pct` (percent, against all-hy4), `savings_cny`, `hy4_share`, `auc`, `accuracy_delta_vs_hy4`.
5. **Improve, at most 3 rounds.** A round is needed when, on validation, the routed accuracy is below all-hy4's or the savings are under 20%. Change **one** thing per round, train under a new name, predict, evaluate with `tuneOnVal`, read `?split=val`:
   - AUC under 0.6 (the router barely separates): more signal — `epochs` 5, or `learningRate` 2e-5.
   - Training loss far below validation loss (overfitting): `learningRate` 5e-6, or `"method":"lora"` (learning rate 1e-4).
   - AUC fine but accuracy below all-hy4: the threshold is too high — evaluate the same checkpoint on validation with a lower fixed `threshold` (`{"checkpoint","split":"val","threshold":0.3}`) and read `<checkpoint>.t0.30?split=val`.
   Keep the round's checkpoint only if it is better on validation (accuracy not below all-hy4 first, then larger savings).
6. **Round log.** After each round write one line in your reply: round, the one change, checkpoint name, validation routed accuracy, all-hy4 accuracy, savings %, AUC, threshold.
7. **Test once.** For the chosen checkpoint, the same way it was chosen on validation: `evaluate {"checkpoint","split":"test","tuneOnVal":true}` (or the same fixed `threshold`), `wait`, then `GET /runs/<run>/metrics/<checkpoint>?split=test` (or `<checkpoint>.t0.30?split=test`).
8. **Deploy.** `POST /deploy {"run","checkpoint","threshold"}`, then `GET /deploy` every 20 seconds until `ready` (loading the model takes a minute or two; give up after 10 minutes and report the `api` job's log). Ask two or three playground questions — one easy (arithmetic), one hard (an olympiad problem) — and note each score, chosen model, latency and cost. The live-test budget (CNY 5 by default) covers them; `live_budget` means stop asking.
9. **Report** a final table, test numbers only:

| Policy | Accuracy | Cost (CNY) |
| --- | --- | --- |
| All hy4-flash | … | … |
| All hy4 | … | … |
| Routed (threshold …) | … | … |
| Oracle | … | … |

Then one line each: savings against all-hy4 (CNY and %), accuracy delta against all-hy4 (points), hy4 share, routing AUC, and the playground results. Say plainly if the router lowered accuracy against all-hy4.

## Training

The body of `POST /runs/<run>/steps/train`; every field is optional and defaults as shown:

| Field | Default | |
| --- | --- | --- |
| `method` | `full` | `full` or `lora` |
| `name` | `<method>-<n>` | the checkpoint name: a-z, 0-9 and `-` |
| `learningRate` | 1e-5 (full), 1e-4 (lora) | |
| `epochs` | 3 | |
| `batchSize` | 16 | per device |
| `gradAccum` | 1 | |
| `cutoffLen` | 2048 | |
| `warmupRatio` | 0.1 | |
| `scheduler` | `cosine` | `linear`, `constant_with_warmup`, `cosine_with_restarts` |
| `loraRank`, `loraAlpha`, `loraDropout` | 16, 32, 0.05 | LoRA only |
| `weightDecay`, `maxGradNorm`, `loggingSteps`, `seed`, `evalOnVal` | 0, 1, 5, 42, true | |

The model is `Qwen3.5-0.8B` with the `qwen3_5` template and thinking off. A `cuda_oom` failure means: halve `batchSize`, double `gradAccum`, start again.
