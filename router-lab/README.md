# RSI with LlamaFactory: Autonomous Qwen3.5 Post-Training on Domain Tasks

A 0.8B model can learn which questions a cheap LLM will get wrong. We fine-tune `Qwen/Qwen3.5-0.8B`
with [LlamaFactory](https://github.com/hiyouga/LlamaFactory) into a **difficulty router**: it reads
a question and gives a score in [0, 1]; above a threshold the question goes to a strong model with
thinking (`hy4`), otherwise to a cheap one without (`hy4-flash`). On 300 held-out questions with
verifiable answers, this lab's router, `s-lora16` (a LoRA r16 fine-tune on the label strings), keeps
accuracy within 1.7 points of always using the strong model while cutting the bill by about a sixth
(17.4%), and the gap to a router that knew the labels (+3.0 points at 53% savings) is the router's
ranking quality. Every table below is rebuilt from the released predictions by one script; every
run can be retrained from its committed config.

![Test cost against accuracy for the routers, the baselines and the ceiling](results/figures/cost_accuracy.svg)

## Main results (test)

Test split, n = 300. A router's threshold is tuned on validation: the cheapest whose validation accuracy is within 1 point of always hy4.

| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| All hy4-flash (no thinking) | 60.7% | -11.7 pt | 0.043 | 99.7% | 0.0% | – |
| All hy4 (thinking) | 72.3% | +0.0 pt | 14.757 | 0.0% | 100.0% | – |
| Oracle (hy4-flash when its first sample is right) | 81.0% | +8.7 pt | 8.467 | 42.6% | 39.3% | – |
| Router s-lora16: strings target, LoRA r16 (this lab's recipe) | 70.7% | -1.7 pt | 12.197 | 17.4% | 70.7% | 0.711 |
| Router base-1: strings target, full fine-tune, for comparison | 72.0% | -0.3 pt | 11.798 | 20.1% | 68.7% | 0.699 |
| Router b1-l64-lr5e5-e5: val-AUC best of the sweep | 70.7% | -1.7 pt | 11.671 | 20.9% | 64.3% | 0.705 |
| Ceiling: the labels as scores | 75.3% | +3.0 pt | 6.912 | 53.2% | 31.3% | 0.990 |

`s-lora16` is this lab's recipe: the label strings as its target, LoRA r16 at learning rate 1e-4
for 3 epochs ([`configs/train/s-lora16.yaml`](configs/train/s-lora16.yaml)). `base-1`, the first
router, trains the same target with a full fine-tune and is shown for comparison only; on this test
set it answers four more questions correctly (72.0% against 70.7%). The val-AUC best is the best of
the 14-run sweep below by validation AUC. The oracle sends a question to hy4 exactly when
hy4-flash's first sample is wrong; the ceiling uses the true labels as scores. Numbers:
`results/main.json`.

## Setup

- **Task.** Route each question to one of two tiers so that accuracy stays near the strong tier's
  while the cost falls. A question's label is the share of the cheap tier's three samples that were
  wrong (0, 0.33, 0.67 or 1); grading is by rule (multiple choice, numbers, short answers), with no
  LLM judge.
- **Tiers.** Both on TokenDance, billed per token at the rates read on 2026-11-28 (CNY per million
  tokens, input / cached / output): **hy4-flash** with thinking off (`reasoning_effort: "none"`),
  0.25 / 0.01 / 1; **hy4** in its default thinking mode, 3 / 0.15 / 9. On the test set, always
  hy4-flash costs CNY 0.043 and always hy4 CNY 14.757 (main table).
- **Router.** `Qwen/Qwen3.5-0.8B` (fetched by LlamaFactory's own download), fine-tuned with LoRA
  (r16 in the recipe) by LlamaFactory 0.9.6 in the image of [`docker/Dockerfile`](docker/Dockerfile)
  (pinned by digest), template `qwen3_5` with thinking off, on one 32 GB GPU.

## Dataset

Dataset v1.1: 1,500 questions from SuperGPQA, MMLU-Pro, MATH-500, AIME 2025, Big-Math and
WebInstruct, each answered three times by hy4-flash and once by hy4; 800 train, 200 validation and
300 test. Sources and licences, sampling, prompt, grading, splits, per-source statistics and the
CNY 81.56 labeling spend are in the [data card](data/README.md).

## Method

- **Expected-value scoring.** The router's score is the expected value over its target's answers,
  each weighted by the fine-tuned model's probability of it by teacher forcing, renormalised over
  the answers ([`tools/score.py`](tools/score.py)). It is deterministic and continuous; reading the
  greedy answer instead collapses to a single score for most questions.
- **Target.** What the router is trained to answer: the label strings (`strings`), the number of
  hy4-flash's wrong samples as one token 0–3 (`count`), or one token 1 when at least one (or two)
  were wrong (`binary`). Count and binary are scored from the first answer token
  ([`src/router_lab/derive.py`](src/router_lab/derive.py)).
- **Checkpoint by validation AUC.** Each run saves a checkpoint every half epoch and keeps the one
  with the best validation AUC (ties by validation loss); validation loss remains the overfitting
  signal.
- **Threshold on validation.** The threshold is the cheapest whose validation accuracy is within
  1 point of always hy4, chosen among every distinct validation score.
- **Test read once.** Each run's test numbers are computed once, at the validation-tuned threshold,
  and never used to choose anything.

## Reproduce

Three levels, from cheapest to most expensive. Run them from the repository root with
[uv](https://docs.astral.sh/uv/) installed.

| Level | What it redoes | Command | Time | Cost |
| --- | --- | --- | --- | --- |
| L0 | every metrics file, table and the figure, from the released predictions | `router-lab/scripts/reproduce_tables.sh` | seconds, CPU | none |
| L1 | one run: train, keep the best checkpoint, score, evaluate | `router-lab/scripts/reproduce_train.sh router-lab/configs/train/s-lora16.yaml` | 5–10 min per run on one 32 GB GPU, once the image is built | none |
| L2 | the dataset: collect, answer with both tiers, label | `router-lab/scripts/00_collect.sh`, `01_answer.sh`, `02_label.sh` | hours (rate-limited calls) | about CNY 80 |

- **L0** writes `results/` again; `git diff --exit-code router-lab/results/` shows the files are
  byte-identical.
- **L1** needs Docker with the NVIDIA runtime and the image
  (`docker build -t llamafactory:router-lab router-lab/docker`). It writes to `router-lab/work/`,
  never to `results/`, and prints the rerun's validation and test numbers beside the committed row
  of `results/sweep.json`. Any config under `configs/train/` works: `base-1.yaml` (the full
  fine-tune) and `best.yaml` (the val-AUC best) too.
  `TEST_SET=router_test_50` scores and evaluates the 50-question smoke set instead
  ([below](#smoke-run-50-test-questions)).
- **L2** needs a TokenDance key (`TOKENDANCE_KEY_FILE`); `DRY_RUN=1 router-lab/scripts/01_answer.sh
  <run dir>` prints the calls and their cost estimate without sending anything.

The scripts and the `router-lab` CLI are documented in [`scripts/README.md`](scripts/README.md).

## Agent route

The same retraining, done by a PenguinHarness Agent with the `@penguinharness/use-llamafactory`
plugin: a LlamaFactory Skill (`use-llamafactory`; the Agent runs `llamafactory-cli` itself) and a
LlamaFactory training app (`llamaboard`, the "LlamaFactory" tab) that lists every run under its
runs root — the Agent's and the ones started from its own launch form — with curves, config,
results and log.

1. Ask the Agent to install the plugin onto itself; the default Agent of a fresh install will do.
   It runs `penguin plugin install @penguinharness/use-llamafactory@0.5.0` (from the plugin
   market, or the release `.tgz` downloaded first) and
   `penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID"`. The Skill joins the
   Agent's Skill list from its next conversation; in the same one, ask it to read the Skill's
   `SKILL.md`.
2. Ask the Agent: *Clone https://github.com/Prism-Shadow/penguin-harness-llm-dev and reproduce
   router-lab's s-lora16 config (L1).* The Skill guides the rest.
3. The Agent prepares the data the config names:
   `uv run --project router-lab router-lab repro prepare --project router-lab --config router-lab/configs/train/s-lora16.yaml --work router-lab/work/s-lora16`.
4. It gets the runs root with `node <skill dir>/scripts/lf.mjs paths`, saves the config as
   `<runsRoot>/s-lora16/config.yaml` with `output_dir: <runsRoot>/s-lora16` and
   `dataset_dir: router-lab/work/s-lora16/run/llamafactory` (absolute paths), and launches
   `llamafactory-cli train <runsRoot>/s-lora16/config.yaml` with its output redirected to
   `<runsRoot>/s-lora16/running_log.txt` followed by the line `llamafactory-cli exited with status $?`.
5. It follows the run with `lf.mjs watch s-lora16` while the curves fill in the workbench.
6. It runs `router-lab/scripts/04_evaluate.sh router-lab/configs/train/s-lora16.yaml <runsRoot>/s-lora16`:
   the checkpoint with the best validation AUC is kept, validation and test are scored, and the
   rerun is compared with `results/sweep.json` in one JSON line (the policies are in
   `router-lab/work/<run>/metrics/`). With `TEST_SET=router_test_50` it scores and evaluates the
   50-question smoke set instead.

A step-by-step lab manual for doing this yourself, in the desktop app or on the command line
(slides in English and Chinese), is in [`manual/`](manual/README.md).

## Smoke run: 50 test questions

The lab manual's command-line route ends with an evaluation on `router_test_50`, 50 of the 300 test
questions, to keep a first run short. It is a smoke run, not a result: the main results above stay
on the 300. [`scripts/subset_test.sh`](scripts/subset_test.sh) draws the 50 with seed 0 from the
strata the 300 were drawn by (difficulty label, hy4 correctness, source), so the label mix
(27 / 4 / 4 / 15 against 160 / 23 / 23 / 94), always-hy4 accuracy (72.0% against 72.3%) and the
source mix follow the 300 as closely as 50 allows; the draw is recorded in
[`data/subset_test_50.json`](data/subset_test_50.json). `TEST_SET=router_test_50` makes
`04_evaluate.sh` and `reproduce_train.sh` score and evaluate only these 50, against the committed
numbers for the same 50; the threshold is still tuned on the 200 validation questions.

The released routers recomputed on the 50 from their predictions (L0, rebuilt by
`reproduce_tables.sh` into `results/test_50.{json,md}`):

Smoke set `router_test_50`, n = 50 of the 300 test questions (seed 0; stratified like the 300, by difficulty label, hy4 correctness and source). Thresholds are tuned on validation, as for the 300.

| Policy | Accuracy | Δ vs all-hy4 | Cost (CNY) | Savings | hy4 share | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| All hy4-flash (no thinking) | 64.0% | -8.0 pt | 0.008 | 99.7% | 0.0% | – |
| All hy4 (thinking) | 72.0% | +0.0 pt | 2.733 | 0.0% | 100.0% | – |
| Oracle (hy4-flash when its first sample is right) | 82.0% | +10.0 pt | 1.626 | 40.5% | 36.0% | – |
| Router s-lora16: strings target, LoRA r16 (this lab's recipe) | 72.0% | +0.0 pt | 2.129 | 22.1% | 72.0% | 0.747 |
| Router base-1: strings target, full fine-tune, for comparison | 72.0% | +0.0 pt | 2.162 | 20.9% | 68.0% | 0.712 |
| Router b1-l64-lr5e5-e5: val-AUC best of the sweep | 70.0% | -2.0 pt | 1.753 | 35.9% | 56.0% | 0.713 |
| Ceiling: the labels as scores | 78.0% | +6.0 pt | 1.409 | 48.4% | 30.0% | 0.991 |

How much more 50 questions vary: 95% percentile bootstrap at the validation-tuned threshold (1,000 resamples) on the 300 and on the 50, and the range over 20 other stratified 50-question draws (seeds 1–20). The 50-question intervals are on average 2.7 times as wide.

| Router | Measure | 300 | 95% interval, 300 | 50 | 95% interval, 50 | 20 other draws of 50 |
| --- | --- | --- | --- | --- | --- | --- |
| s-lora16 | Δ vs all-hy4 (pt) | -1.7 | -4.3 to +1.0 | +0.0 | -6.0 to +6.0 | -8.0 to +2.0 |
| s-lora16 | Savings (%) | 17.4 | 11.9 to 23.5 | 22.1 | 7.4 to 39.2 | 4.3 to 24.5 |
| s-lora16 | AUC | 0.711 | 0.648 to 0.771 | 0.747 | 0.585 to 0.895 | 0.577 to 0.848 |
| base-1 | Δ vs all-hy4 (pt) | -0.3 | -3.7 to +2.3 | +0.0 | -8.0 to +8.0 | -4.0 to +4.0 |
| base-1 | Savings (%) | 20.1 | 14.4 to 26.4 | 20.9 | 8.7 to 35.6 | 9.8 to 27.9 |
| base-1 | AUC | 0.699 | 0.638 to 0.755 | 0.712 | 0.544 to 0.849 | 0.604 to 0.842 |
| b1-l64-lr5e5-e5 | Δ vs all-hy4 (pt) | -1.7 | -4.3 to +1.0 | -2.0 | -12.0 to +6.0 | -4.0 to +4.0 |
| b1-l64-lr5e5-e5 | Savings (%) | 20.9 | 15.1 to 26.8 | 35.9 | 18.6 to 55.1 | 9.3 to 28.3 |
| b1-l64-lr5e5-e5 | AUC | 0.705 | 0.644 to 0.763 | 0.713 | 0.559 to 0.853 | 0.620 to 0.865 |

One question is 2 points of accuracy here. On this draw s-lora16 matches always hy4 (it is 1.7
points below on the 300) and ties base-1, which is ahead on the 300; s-lora16's AUC is 0.747
against 0.711, and the val-AUC best's savings (35.9%) lie above the range of the 20 other draws:
read a 50-question number as "the pipeline works and lands near the 300's", never as a ranking.

**The smoke run, for real** (vps4, 2026-12-10: the PenguinHarness CLI 0.2.22, `use-llamafactory`
0.4.0, deepseek-flash as the Agent's model, one RTX 5090). In turn 1 the Agent fine-tuned
Qwen3.5-0.8B on `router_train` with the s-lora16 recipe (LoRA r16, learning rate 1e-4) for 30
steps: 77 s of training, average train loss 0.360 (0.169 at the last step), eval loss 0.180 at step
15 and 0.186 at step 30. In turn 2 it ran
`TEST_SET=router_test_50 GPU=1 router-lab/scripts/04_evaluate.sh router-lab/configs/train/sweep/s-lora16.yaml <run folder>`
(107 s, creating the Python environment included):

| On the 50 | 30-step smoke run | s-lora16, committed |
| --- | --- | --- |
| Kept checkpoint (val AUC) | 30 (0.606) | 125 (0.688) |
| Accuracy (Δ vs all-hy4) | 74.0% (+2.0 pt) | 72.0% (+0.0 pt) |
| Savings | 11.0% | 22.1% |
| hy4 share | 86.0% | 72.0% |
| AUC | 0.644 | 0.747 |

Thirty steps give a working pipeline, not a finished router: its AUC is above chance but well
below the full run's, so the threshold sends most questions to hy4, which buys accuracy and halves
the savings. The evaluation calls no model; it replays the recorded outcomes, and the router scores
the 200 validation and 50 test questions on the GPU. The only paid calls in this route are the
Agent's own: 40 deepseek-flash requests, CNY 0.177 for turn 1 and 0.059 for turn 2 (CNY 0.236 at
the peak list price).

## Sweep / ablations

Sorted by validation AUC. Test columns use the validation-tuned threshold; always hy4 scores 72.3% on test.

| Run | Target | Method | LR | Epochs | Balance | Kept step | Val AUC | Val threshold | Test AUC | Test acc (Δ) | Test savings | hy4 share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1-l64-lr5e5-e5 | binary>=1 | LoRA r64 | 5.0e-5 | 5 | none | 150 | 0.741 | 0.3486 | 0.705 | 70.7% (-1.7 pt) | 20.9% | 64.3% |
| b1-l64-lr5e5 | binary>=1 | LoRA r64 | 5.0e-5 | 3 | none | 150 | 0.736 | 0.0293 | 0.741 | 71.7% (-0.7 pt) | 10.2% | 76.0% |
| b1-l64-lr5e5-bal | binary>=1 | LoRA r64 | 5.0e-5 | 3 | oversample | 160 | 0.736 | 0.0293 | 0.723 | 70.0% (-2.3 pt) | 35.9% | 49.3% |
| b1-l64-lr5e5-e2 | binary>=1 | LoRA r64 | 5.0e-5 | 2 | none | 100 | 0.708 | 0.2689 | 0.737 | 71.3% (-1.0 pt) | 22.5% | 58.3% |
| b1-lora64 | binary>=1 | LoRA r64 | 1.0e-4 | 3 | none | 125 | 0.703 | 0.0036 | 0.693 | 70.0% (-2.3 pt) | 16.0% | 68.7% |
| t-bin1 | binary>=1 | full | 1.0e-5 | 3 | none | 150 | 0.698 | 0.0534 | 0.689 | 69.7% (-2.7 pt) | 22.2% | 59.7% |
| b1-l64-lr5e5-e5-bal | binary>=1 | LoRA r64 | 5.0e-5 | 5 | oversample | 160 | 0.697 | 0.0017 | 0.683 | 70.3% (-2.0 pt) | 20.1% | 65.7% |
| s-lora16 | strings | LoRA r16 | 1.0e-4 | 3 | none | 125 | 0.688 | 0.1920 | 0.711 | 70.7% (-1.7 pt) | 17.4% | 70.7% |
| base-1 | strings | full | 1.0e-5 | 3 | none | 125 | 0.683 | 0.1268 | 0.699 | 72.0% (-0.3 pt) | 20.1% | 68.7% |
| bal-1 | strings | full | 1.0e-5 | 3 | oversample | 192 | 0.677 | 0.0012 | 0.669 | 71.0% (-1.3 pt) | 19.7% | 70.7% |
| t-count | count | full | 1.0e-5 | 3 | none | 150 | 0.655 | 0.1743 | 0.685 | 71.3% (-1.0 pt) | 12.1% | 74.3% |
| b1-lora16 | binary>=1 | LoRA r16 | 1.0e-4 | 3 | none | 125 | 0.653 | 0.2227 | 0.683 | 72.3% (+0.0 pt) | 4.1% | 87.7% |
| b1-l64-lr2e4 | binary>=1 | LoRA r64 | 2.0e-4 | 3 | none | 125 | 0.632 | 0.0759 | 0.693 | 71.3% (-1.0 pt) | 7.2% | 79.7% |
| t-bin2 | binary>=2 | full | 1.0e-5 | 3 | none | 50 | 0.599 | 0.2018 | 0.576 | 72.7% (+0.3 pt) | 3.5% | 95.7% |

Each run changes one thing from the best so far, in order: target, method and LoRA rank, learning
rate, epochs, label balancing. Configs: `configs/train/sweep/<run>.yaml`; predictions, the kept
checkpoint's selection and the trainer log: `results/predictions/<run>/`; numbers:
`results/sweep.json`.

## Limitations

- **Validation optimism.** With 200 validation questions the validation AUC moves by about 0.04 from
  sampling alone, so the top runs are tied on validation; the val-AUC best scores 0.741 there and
  0.705 on test.
- **The recipe costs accuracy.** At its validation-tuned threshold s-lora16 is 1.7 points below
  always hy4 on test, as is the val-AUC best. Chosen on test, s-lora16's scores reach always-hy4
  accuracy at 15.0% savings and the val-AUC best's only at 7.0% (`test_reference` in
  `results/sweep.json`), for reference only.
- **Small n.** 300 test questions: one question is a third of a point of accuracy.
- **Upstream hangs.** In live tests some hy4 calls returned nothing within the gateway's 900 s upstream
  timeout; `tools/replay.py` records each with its request id and skips it.

## Citation

```bibtex
@misc{router_lab_2026,
  title        = {RSI with LlamaFactory: Autonomous Qwen3.5 Post-Training on Domain Tasks},
  author       = {Prism-Shadow},
  year         = {2026},
  howpublished = {\url{https://github.com/Prism-Shadow/penguin-harness-llm-dev/tree/main/router-lab}},
  note         = {PyTorch Day talk; difficulty router between hy4-flash and hy4}
}
```

## License and acknowledgements

The code is Apache-2.0 ([`LICENSE`](../LICENSE)). Training and serving use
[LlamaFactory](https://github.com/hiyouga/LlamaFactory) (Apache-2.0) and
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache-2.0). The questions come from
SuperGPQA (ODC-BY), MMLU-Pro (MIT), MATH-500 (MIT), AIME 2025 (MIT), Big-Math (Apache-2.0) and
WebInstruct (Apache-2.0); each candidate records its licence, and the data card lists the sources
and revisions. The two tiers are TokenDance's hy4 and hy4-flash.
