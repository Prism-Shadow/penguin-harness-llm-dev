---
name: router-lab
description: Drive the Router Lab workbench end to end — train Qwen3.5-0.8B with LlamaFactory into a difficulty router (question in, a score in [0, 1] out; above the threshold goes to the strong tier, the rest to the cheap tier), improve it on the validation split, evaluate it once on test, deploy it and report the cost savings against always using the strong tier. Use whenever the user asks to train, improve, evaluate, deploy or test the router, or to build its dataset.
version: 2026.11.30.1
---

# Router Lab

The Router Lab workbench (id `router_lab`) belongs to this Agent. It runs every step as a job — a Docker container with LlamaFactory for train, predict and the router's API, a detached process of the pipeline CLI for the rest — and answers one JSON API. You drive that API; you never run `docker`, `llamafactory-cli` or the pipeline yourself, and you never read or print a provider key (the workbench passes only its file's path to the pipeline).

## The two tiers

The router chooses between two tiers, set in the workbench's settings (`GET /settings` → `settings.tiers`): by default TokenDance's **hy4-flash with thinking off** (the cheap tier) and **hy4 in its default thinking mode** (the strong tier), each priced from its own table. The other preset is DeepSeek V4.1 Flash at reasoning effort low and high. The labels, the gateway, the playground and the replay all use exactly these tiers. Never change the tiers yourself: they must match how the dataset was labeled.

The router's score is the expected value over what it was trained to answer (`target`): the four label strings (0.00, 0.33, 0.67, 1.00), the number of the cheap tier's three samples that were wrong (one token, 0–3), or whether at least one (or two) were wrong (one token, 0/1). Each answer is weighted by the fine-tuned model's probability of it, giving a continuous number in [0, 1], the same in prediction and in the deployed router.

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

When a job fails, its `error` has the same shape. Act on `next` when it names something you can change through the API (a smaller batch, a setting, a step to run first). When it does not — a traceback, a `KeyError`, a format the pipeline does not expect — stop and report the job id, `error.message` and the last lines of its log (`GET /jobs/<id>/logs`). Do not read, debug or edit the workbench's, the plugin's or the pipeline's code, and do not run their commands yourself: that is a bug for the maintainers, and working around it would make the numbers untrustworthy.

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
| `POST /runs/<run>/steps/train/preview` | same body | `{command, files}`: the docker line and the YAML, nothing started; with `balance`, the YAML opens with how many rows each label gets repeated |
| `GET /runs/<run>/checkpoints` | | `{checkpoints: [{name, method, status, args, finalLoss, complete, predictions, metrics}]}` |
| `POST /runs/<run>/steps/predict` | `{"checkpoint"}` | `{job}`: scores validation and test by expected value |
| `POST /runs/<run>/steps/evaluate` | `{"checkpoint","split":"val","tuneOnVal":true}` (tuned within `maxAccDrop`, 0.01 by default); `"threshold":0.4` instead of `tuneOnVal` fixes it; `"split":"test"` for the one test evaluation | `{job}` |
| `GET /runs/<run>/metrics` | | `{metrics: [names]}`: `<checkpoint>.val` and `<checkpoint>`, with `.t0.40` before `.val` for a fixed threshold (or `.d2.0` for a `maxAccDrop` other than the default) |
| `GET /runs/<run>/metrics/<checkpoint>?split=val` | | `{summary, metrics}`: the validation numbers — what you tune on (`<checkpoint>.t0.40?split=val` for a fixed threshold). Read `summary` (see *Metrics*); `metrics` is the pipeline's file as written |
| `GET /runs/<run>/metrics/<checkpoint>?split=test` | | the same for the test split — read once, at the end |
| `GET /jobs?run=&kind=&status=`, `GET /jobs/<id>` | | `{jobs}`, `{job}` (a train job adds `train: {points, percentage, remaining, checkpoints, best}`: `points` holds the training `loss` and the validation `evalLoss` by step; `checkpoints` the half-epoch checkpoints with their `valAuc` and `evalLoss`; `best` the one kept) |
| `GET /jobs/<id>/wait?timeout=30` | | holds up to 30 s, then `{job}` |
| `GET /jobs/<id>/logs?cursor=-4000` | | `{text, cursor}`: the last 4000 bytes; pass `cursor` back for more |
| `POST /jobs/<id>/abort` | | `{job}` |
| `POST /deploy` | `{"run","checkpoint","threshold"}` | starts the `api` and `serve` jobs |
| `GET /deploy` | | `{ready, health, url, stats, live}`; `ready` once both servers answer and the router model has answered a warm-up request (the first one takes about 20 s) |
| `POST /deploy/stop` | | stops both |
| `POST /playground/ask` | `{"question"}` | `{answer, score, tier, threshold, latencyMs, costCny, costIfStrongCny, reasoningTokens, live}`; a hard question on the strong tier can take minutes (the workbench waits up to 5) |
| `POST /playground/replay` | `{"n":10}` | `{job}`: `n` test questions live through the gateway |

## The loop

**The test split is never used for tuning.** Every decision — which change to try, which threshold, which checkpoint to keep — is made on the validation split (`?split=val`). You read test metrics once, for the checkpoint you finally chose, and you never retrain after reading them.

1. **Check.** `GET /doctor`. If the image check fails, `POST /image/build` and `wait` for it. For any other failing check, tell the user its `fix` and stop; do not work around it.
2. **Data.**
   - *Bundled* (the default, costs nothing): `POST /runs {"from":"bundled"}` → run `bundled-v1`. Never relabel it.
   - *A new dataset*, only when the user asks: `POST /runs {"from":"new","id":…}`, then `collect`, then `answer {"mode":"pilot"}`, then `label`, and read `GET /runs/<run>/stats`: `gates.ok` must be true (the cheap tier wrong at least once while the strong tier is right ≥ 25%; the cheap tier always right ≤ 65%). If it is false, stop and report the gate numbers. Otherwise `answer {"mode":"full"}` (it stops before crossing the labeling budget) and `label` again.
3. **Baseline.** `POST /runs/<run>/steps/train {}` — the defaults are the baseline, the best on validation in a sweep on dataset v1.1: LoRA at rank 64 (alpha 128), learning rate 5e-5, 5 epochs, the `binary` target (1 when the cheap tier got at least one of 3 samples wrong), batch 2 with gradient accumulation 8 (an effective 16), cutoff 2048, cosine, warmup 0.1, no label balancing. `wait` for it, then `predict` the checkpoint, `wait`, then `evaluate {"checkpoint","split":"val","tuneOnVal":true}`, `wait`.
4. **Read validation.** `GET /runs/<run>/metrics/<checkpoint>?split=val` and take its `summary` (see *Metrics*). Read the train job's curve too (`GET /jobs/<train job id>` → `train.points`, `train.checkpoints` and `train.best`): a run with a validation split saves a checkpoint every half epoch, scores each on validation after training, and keeps the one with the best validation AUC (a tie goes to the lower validation loss), not the last one.
5. **Improve, at most 3 rounds.** A round is needed when, on validation, `summary.accuracyDelta` is below −0.01 (the routed accuracy more than 1 point below always-strong), `summary.savingsPercent` is under 20, or `summary.auc` is under 0.65 or `null`. Change **one** thing per round — one of these moves — train under a new name, predict, evaluate with `tuneOnVal`, read `?split=val`:
   - Read the curve first: **validation loss rising while training loss falls means overfitting** — reduce `epochs` or `learningRate`, or switch to LoRA. When both losses are still falling at the end, the run stopped too early: more `epochs`.
   - `learningRate`: halve it when overfitting, double it when AUC is low and the curve shows no overfitting (LoRA defaults to 5e-5; full fine-tuning to 1e-5).
   - `epochs`: fewer when overfitting; more when both losses still fall at the end.
   - LoRA ↔ full: `"method":"full"` (learning rate 1e-5, 3 epochs) or back to LoRA.
   - `loraRank` (LoRA only): 16 (with `loraAlpha` 32) for less capacity when overfitting.
   - `target`: `strings`, `count` or `binary` (with `binaryCut` 1 or 2) — what the router learns to answer. Each run's validation AUC tells which separates better on this dataset.
   - `balance`: `"balance":"oversample"` when the router gives (nearly) every question one score — `auc` `null` or about 0.5, `strongShare` 0 — because most labels are 0.00 (`GET /runs/<run>/stats` histogram). It trains on a copy of the training split with the rare labels repeated; `balanceRatio` below 1 lifts them only part of the way. Validation and test are untouched. Preview first to see how many rows each label gets.
   - the threshold: when AUC is fine but accuracy is below always-strong, evaluate the same checkpoint on validation with a lower fixed `threshold` (`{"checkpoint","split":"val","threshold":0.3}`) and read `<checkpoint>.t0.30?split=val`. This round trains nothing.
   Keep the round's checkpoint only if its validation `auc` is higher; when two are within about 0.01 AUC of each other, prefer the larger validation `savingsPercent` at the tuned threshold. AUC comes first because it ranks every validation question's score, while savings on 200 questions at one threshold move with a handful of questions and are too noisy to rank checkpoints by.
6. **Round log.** Every round's numbers come from that round's own validation evaluation, even when its predictions look like the last round's. After each round write one line in your reply: round, the one change (for example `balance oversample`), checkpoint name, and on validation the routed accuracy, the always-strong accuracy, `savingsPercent`, `auc` and `threshold`; add "overfitting" with the best step when the validation loss rose while the training loss fell.
7. **Test once.** For the chosen checkpoint, the same way it was chosen on validation: `evaluate {"checkpoint","split":"test","tuneOnVal":true}` (or the same fixed `threshold`), `wait`, then `GET /runs/<run>/metrics/<checkpoint>?split=test` (or `<checkpoint>.t0.30?split=test`).
8. **Deploy.** `POST /deploy {"run","checkpoint","threshold"}`, then `GET /deploy` every 20 seconds until `ready` (loading the model takes a minute or two; give up after 10 minutes and report the `api` job's log). Ask exactly two playground questions, always through `POST /playground/ask` (never the gateway's URL directly: only the workbench counts the live-test budget) — one easy (arithmetic), one hard (an olympiad problem) — and note each score, tier, reasoning tokens, latency and cost. Do not run a replay unless the user asks: live calls cost money. `live_budget` means stop asking.
9. **Report** a final table, test numbers only:

| Policy | Accuracy | Cost (CNY) |
| --- | --- | --- |
| Always cheap tier | … | … |
| Always strong tier | … | … |
| Routed (threshold …) | … | … |
| Oracle | … | … |

Then one line each: savings against always the strong tier (CNY and %), accuracy delta against it (points), the strong-tier share, routing AUC, and the playground results. Say plainly if the router lowered accuracy against always the strong tier. Name the tiers as the settings do (for example hy4-flash without thinking, hy4 with thinking).

## Metrics

`summary` names every number once, in the tiers' words. Accuracies and shares are fractions in [0, 1]; costs are CNY.

| Field | Meaning |
| --- | --- |
| `threshold` | a score above it goes to the strong tier; with `tuneOnVal`, the cheapest threshold on validation whose accuracy is at most `maxAccDrop` below always-strong's, so the router cannot win by sending everything to the cheap tier at a large accuracy loss |
| `maxAccDrop` | when tuned: the accuracy below always-strong the threshold may give up on validation — 0.01 (1 point) by default; keep the default |

A test read also returns `operating`: the test accuracy and savings at each threshold, the validation-tuned point (`tuned`, the result) and `reference`, the cheapest threshold whose test accuracy reaches always-strong's. `reference` is chosen on test: it is for reference only — never deploy it, tune on it or report it as the result.
| `tuningFallback` | when tuned: true when no threshold stayed within `maxAccDrop`, so the most accurate one was taken |
| `policies.routed`, `.strong`, `.cheap`, `.oracle`, `.random` | each `{accuracy, costCny, strongShare}`: routed, always strong, always cheap, the oracle (cheap when its first sample is right), random at the routed strong share |
| `savingsCny`, `savingsPercent` | cost(always strong) − cost(routed), in CNY and in percent (0–100) |
| `accuracyDelta` | accuracy(routed) − accuracy(always strong); negative means the router lost accuracy |
| `strongShare` | the share of questions routed to the strong tier |
| `auc` | how well the score separates the questions the cheap tier gets wrong; `null` when the split has no such question or the scores are all equal, which tells you nothing about separation (a constant score is a router that has not learned: treat it as needing a round) |
| `sweep` | `{threshold, accuracy, costCny}` from 0 to 1 in steps of 0.05 |

## Training

The body of `POST /runs/<run>/steps/train`; every field is optional and defaults as shown:

| Field | Default | |
| --- | --- | --- |
| `method` | `lora` | `lora` or `full` |
| `name` | `<method>-<n>` | the checkpoint name: a-z, 0-9 and `-` |
| `learningRate` | 5e-5 (lora), 1e-5 (full) | |
| `epochs` | 5 (lora), 3 (full) | |
| `batchSize` | 2 | per device |
| `gradAccum` | 8 | |
| `cutoffLen` | 2048 | |
| `warmupRatio` | 0.1 | |
| `scheduler` | `cosine` | `linear`, `constant_with_warmup`, `cosine_with_restarts` |
| `loraRank`, `loraAlpha`, `loraDropout` | 64, 128, 0.05 | LoRA only |
| `target` | `binary` | `strings` (0.00/0.33/0.67/1.00), `count` (one token 0–3: the cheap tier's wrong samples of 3) or `binary` (one token: 1 when at least `binaryCut` were wrong) |
| `binaryCut` | 1 | with `binary`: 1 or 2 |
| `weightDecay`, `maxGradNorm`, `loggingSteps`, `seed` | 0, 1, 5, 42 | |
| `evalOnVal` | true | validation loss and a checkpoint every half epoch; after training, the checkpoint kept is the one with the best validation AUC |
| `balance` | `none` | `oversample` trains on a copy of the training split in which every label rarer than the most common one is repeated up to a target count; the baseline keeps `none` |
| `balanceRatio` | 1 | with `oversample`: the target as a share of the most common label's count (0.05–1); 1 balances fully |

The model is `Qwen3.5-0.8B` with the `qwen3_5` template and thinking off. A `cuda_oom` failure means: halve `batchSize`, double `gradAccum`, start again.
