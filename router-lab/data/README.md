# Router Lab dataset v1.1: when hy4-flash without thinking is enough

**v1.1 (2026-11-29):** the non-test items are re-split into **800 train / 200 val** (v1 had
900 / 100). With 100 validation questions, the 1-point accuracy limit for threshold tuning was a
single question. The test split is byte-identical to v1: the same 300 ids, the same
`outcomes_test.jsonl` and the same `router_test.json`. The answers and labels are unchanged; only
the train/val assignment, `outcomes_val.jsonl`, `stats.json`, the predictions and the metrics
changed. The SHA-256 hashes of the test split, identical in v1 and v1.1:

| Artifact | SHA-256 |
| --- | --- |
| sorted test ids (300, newline-joined) | `5ad368d57a12ca3ed5419bb32a34c1d80c6919aa6e5a666c8791781b77a29761` |
| `outcomes_test.jsonl` | `48416f917c699a6dd3eaf96ec7d34aec1e111e9eac457f9747962b7d3b36c53a` |
| `llamafactory/router_test.json` | `771338c70aeedb49557b2e54f2f831ff17a2946d9b3ed875a1f6c2c5c851cdf4` |

Difficulty labels for routing questions between two TokenDance tiers:
- **cheap:** `hy4-flash` with thinking off, `reasoning_effort: "none"`;
- **strong:** `hy4` in its default mode, which thinks.

Every question has a verifiable answer and is graded by rule, with no LLM judge. A router fine-tuned
on these labels (`Qwen/Qwen3.5-0.8B` with LlamaFactory) predicts, from the question alone, how
likely the cheap tier is to get it wrong. Questions above a threshold go to hy4; the rest go to
hy4-flash.

- **Label:** `difficulty = (hy4-flash samples wrong, of 3) / 3`, so `0.00`, `0.33`, `0.67` or `1.00`.
- **Excluded from training:** items both tiers fail (hy4 wrong and hy4-flash 0/3) carry no routing
  signal. They are kept in test, so test accuracy and cost stay honest.
- **Benefit:** savings = cost(all → hy4) − cost(routed), each tier at its own TokenDance billed
  price, measured on the test outcomes recorded here. The router must not lower accuracy against
  all-hy4.

## Headline (test split, 300 items, recorded outcomes)

| Policy | Accuracy | Cost (CNY) | Savings vs all-hy4 | Accuracy vs all-hy4 |
| --- | --- | --- | --- | --- |
| all hy4-flash (no thinking) | 60.7% | 0.04 | 99.7% | −11.7 pt |
| **all hy4** (the baseline) | **72.3%** | **14.76** | – | – |
| oracle: hy4-flash when its first sample is right, else hy4 | 81.0% | 8.47 | 42.6% | +8.7 pt |
| the labels as scores, threshold 0.67 tuned on the 200 val questions | 75.3% | 6.91 | **53.2%** | +3.0 pt |
| random at the same hy4 share (31%) | 64.2% | 4.61 | 68.7% | −8.1 pt |

The labels predictor uses the true difficulty labels, so it is a ceiling for what a router trained
on them can reach. It sends 31% of the questions to hy4, pays 47% of the all-hy4 cost and is more
accurate, because on 8% of all questions hy4 is wrong where hy4-flash is right. The gap between the two
tiers is real:
- an hy4 call costs 376 times a no-think hy4-flash call (5,439 vs 83 completion tokens, at 9 vs
  1 CNY per million);
- yet hy4-flash alone is right on 61% of the questions.

## Files

| Path | Content |
| --- | --- |
| `candidates.jsonl` | 1,500 questions: `{id, source, subject, difficulty_hint?, question, choices?, answer, answer_type, license, rel_tol?}`. |
| `answers.jsonl` | 6,000 calls (hy4-flash@none ×3 and hy4 ×1 per question): final answer, correctness, usage, cost, tariff, finish reason, latency. 150 hy4 rows come from the first pilot and are marked `restored_from`. Reasoning text is not committed. |
| `answers.superseded.jsonl` | 33 pilot calls cut off at 4,096 tokens and asked again at 16,384. |
| `answers.archived.jsonl` | The rejected tiers' calls, kept as evidence: hy4-flash with thinking (450) and DeepSeek low/high (600). |
| `labeled.jsonl` | `{id, source, cheap_correct, strong_correct, difficulty, split, excluded_reason?}`. |
| `llamafactory/` | `dataset_info.json` and `router_train.json` / `router_val.json` / `router_test.json` (alpaca: `instruction`, `input`, `output`, plus `id`). |
| `outcomes_test.jsonl`, `outcomes_val.jsonl` | `{id, source, cheap: {correct, cost_cny}, strong: {correct, cost_cny}}`, which `evaluate` replays. |
| `llamafactory/router_test_50.json`, `outcomes_test_50.jsonl`, `subset_test_50.json` | The smoke set: 50 of the 300 test items, their outcomes, and the record of the draw (seed, strata, mixes, ids). |
| `stats.json` | Per-source and per-tier statistics, label histogram, splits, gates, spend. |
| `../results/predictions/{zero,one,labels}/` | The trivial predictors; `../results/metrics/` holds their evaluations (rebuilt by `scripts/reproduce_tables.sh`). |
| `answer.json`, `collect.json` | The answering and sampling settings. |
| `../results/pilots/*/stats.json` | The three 150-question pilots behind the choice of tiers (below). |

`router-lab label --run router-lab/data --val-frac 0.2` reproduces `labeled.jsonl`, the LlamaFactory
files, the outcomes and `stats.json` exactly. The test split does not depend on `--val-frac`. `label`
writes `dataset_info.json` without the smoke set; `router-lab/scripts/subset_test.sh` then adds it
back and rewrites the smoke set's files byte for byte.

## Why these tiers: three pilots on the same 150 questions

| Pilot | cheap wrong at least once & strong right (needs ≥ 25%) | cheap always right (needs ≤ 65%) | cheap / strong accuracy |
| --- | --- | --- | --- |
| hy4-flash vs hy4, **both thinking** | 3.3% | 85% | 88% / 81% |
| `deepseek-flash` at reasoning effort **low vs high** | 4.0% | 83% | 85% / 84% |
| **hy4-flash without thinking vs hy4 thinking** (this dataset) | 30.0% | 54% | 64% / 81% |

A router pays off only when the strong tier is clearly stronger.
- **Both thinking:** hy4-flash matched or beat hy4. hy4 thought 2.4 times as long and ran out of
  tokens more often.
- **Two efforts of one model** barely differ. They agreed on the final answer for 123 of 150
  questions, and a high-effort call cost only 1.19 times a low-effort one.
- **A non-thinking cheap tier** opens the gap the router exploits.

The full dataset passes the same gates: 25.3% and 53.3%.

## Per-source statistics

| Source | Items | hy4-flash first-sample acc. | flash 3/3 | flash mixed | flash 0/3 | hy4 acc. | flash wrong, hy4 right | hy4 wrong, flash right | both wrong | CNY per item |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| supergpqa | 450 | 48.9% | 39.6% | 18.2% | 42.2% | 61.3% | 32.0% | 14.7% | 20.7% | 0.0703 |
| mmlu_pro | 225 | 78.7% | 72.4% | 14.2% | 13.3% | 88.0% | 20.0% | 6.2% | 4.4% | 0.0349 |
| math500 | 150 | 79.3% | 73.3% | 16.0% | 10.7% | 100.0% | 26.7% | 0.0% | 0.0% | 0.0198 |
| aime2025 | 30 | 20.0% | 20.0% | 3.3% | 76.7% | 80.0% | 60.0% | 0.0% | 20.0% | 0.0735 |
| bigmath | 300 | 73.7% | 68.3% | 11.0% | 20.7% | 83.7% | 18.0% | 3.0% | 12.0% | 0.0297 |
| webinstruct | 345 | 47.0% | 39.7% | 15.7% | 44.6% | 55.9% | 22.6% | 9.6% | 30.4% | 0.0623 |
| **all** | 1500 | 60.3% | 53.3% | 15.1% | 31.7% | 72.8% | 25.3% | 8.1% | 16.7% | 0.0501 |

| Tier | Calls | Accuracy | Mean prompt tokens | Mean completion tokens (reasoning) | Truncated | Missing / unreadable `Answer:` | Spend (CNY) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cheap (`hy4-flash@none`) | 4500 | 60.8% | 243 | 83 (0) | 0 | 8 / 45 | 0.60 |
| strong (`hy4`) | 1500 | 72.8% | 240 | 5,439 (5,392) | 183 (12.2%) | 183 / 15 | 74.50 |

hy4 is cut off at 16,384 tokens on 12.2% of questions: SuperGPQA 21%, AIME 20%, WebInstruct 14%,
MMLU-Pro 8%, Big-Math 6%, MATH 0%. A cut-off answer has no `Answer:` line and counts as wrong. A
larger cap was not affordable within the budget, so these items become both-wrong (test only) or
hy4-flash-right. hy4-flash without thinking sometimes answers with option text instead of a letter;
that is counted as unreadable and wrong.

## Labels and splits

| Difficulty | 0.00 | 0.33 | 0.67 | 1.00 |
| --- | --- | --- | --- | --- |
| Items | 799 | 113 | 113 | 475 |

- **Test:** 300, stratified by (source, hy4-flash correct count, hy4 correct), drawn from all 1,500.
- **Validation:** 200, 20% of the remaining 1,000 non-excluded items, stratified by (source,
  hy4-flash correct count).
- **Train:** 800.
- **Excluded:** 250 both-wrong items. 200 of them are outside every split, and 50 are in test.
- **Smoke set:** `router_test_50`, 50 of the 300 test items for runs that only check the pipeline
  (the lab manual's command-line route). `scripts/subset_test.sh` draws it with seed 0 from the
  test split's own strata (difficulty, hy4 correct, source), by controlled rounding: labels
  27 / 4 / 4 / 15, hy4 right on 36 (72.0% against 72.3%), and per source aime2025 1, bigmath 10,
  math500 5, mmlu_pro 8, supergpqa 15, webinstruct 11. It is not a second test split: the 95%
  intervals of numbers on it are about 2.7 times as wide as on the 300 (`../results/test_50.md`).

| Split | 0.00 | 0.33 | 0.67 | 1.00 | Total |
| --- | --- | --- | --- | --- | --- |
| train | 510 | 72 | 72 | 146 | 800 |
| val | 129 | 18 | 18 | 35 | 200 |
| test | 160 | 23 | 23 | 94 | 300 |

Test has more 1.00 labels than train and val, because the 50 both-wrong items it keeps all have
difficulty 1.00.

| Source | Train | Val | Test | Unused (both wrong) |
| --- | --- | --- | --- | --- |
| supergpqa | 229 | 57 | 90 | 74 |
| mmlu_pro | 138 | 33 | 46 | 8 |
| math500 | 97 | 24 | 29 | 0 |
| aime2025 | 16 | 4 | 5 | 5 |
| bigmath | 168 | 43 | 60 | 29 |
| webinstruct | 152 | 39 | 70 | 84 |

**Threshold tuning on val.** Validation holds no both-wrong items, so its accuracies run higher than
test's: all-hy4 is 86.0% on val against 72.3% on test. With the labels as scores, every threshold
from 0.67 up to, but not including, 1.0 routes only difficulty-1.00 questions to hy4. On val that gives 89.5% accuracy and
saves 75.6% of the all-hy4 cost; it is the cheapest threshold that keeps all-hy4 accuracy, so tuning
picks 0.67, the lowest threshold that gives that policy. `evaluate` tunes over the distinct
validation scores, 0, 1 and the 0.05 grid. Lower thresholds raise val accuracy to 91.5% (0.5) or 94.5% (0.3), at 64.4% and 54.2%
savings.

The router prompt (`instruction`) is `Rate how likely a small fast model is to answer this question
wrong. Reply with one number between 0 and 1.`. The `input` is the question exactly as the tiers saw
it, and the `output` is the difficulty.

## Sources

| Key | Hugging Face id (revision) | Split | Released | Licence |
| --- | --- | --- | --- | --- |
| `supergpqa` | [`m-a-p/SuperGPQA`](https://huggingface.co/datasets/m-a-p/SuperGPQA) (`4430d44`) | train | 2025-02 | ODC-BY |
| `mmlu_pro` | [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`b189ec7`) | test | 2024-06 | MIT |
| `math500` | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) (`6e4ed1a`) | test | 2024-02 | MIT ¹ |
| `aime2025` | [`opencompass/AIME2025`](https://huggingface.co/datasets/opencompass/AIME2025) (`a6ad95f`), configs `AIME2025-I`, `AIME2025-II` | test | 2025-02 | MIT ² |
| `bigmath` | [`open-r1/Big-Math-RL-Verified-Processed`](https://huggingface.co/datasets/open-r1/Big-Math-RL-Verified-Processed) (`c79efbb`), config `all` | train | 2025-02 | Apache-2.0 ³ |
| `webinstruct` | [`TIGER-Lab/WebInstruct-verified`](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified) (`3e8a350`) | train | 2025-05 | Apache-2.0 |

1. The card declares no licence; the problems come from the MATH benchmark (MIT) through `openai/prm800k` (MIT).
2. The card's licence; the problems are from the 2025 AIME I and II, published by the Mathematical Association of America.
3. `SynthLabsAI/Big-Math-RL-Verified` (Apache-2.0) is gated, so the ungated `open-r1` copy of the same problems is used; the upstream licence is recorded.

Every licence allows redistribution, so question text is committed, and each candidate carries its
`license`. Hand checks found wrong gold answers in both WebInstruct and Big-Math. One example: an
annuity-due payment whose gold is the ordinary-annuity value. WebInstruct's high both-wrong share
(30%) partly reflects that.

## Sampling (`router-lab collect --size 1500 --seed 0`)

- **Mix:** SuperGPQA 30%, MMLU-Pro 15%, MATH-500 10%, AIME 2025 2% (all 30), Big-Math 20%,
  WebInstruct 23%. Four of the six sources, about 85% of the items, are 2025 releases. No source
  dates its items, so the preference for 2025 is applied through the mix.
- **Strata:** each source is split by (subject, difficulty bucket):
  - SuperGPQA: discipline × difficulty;
  - MMLU-Pro: category × origin;
  - MATH: subject × level;
  - Big-Math: domain × Llama-8B solve-rate quintile;
  - WebInstruct: category × difficulty.

  Each stratum's share is proportional to sqrt(size) × difficulty weight. The easiest slices are
  thinned: SuperGPQA easy 0.5; MMLU-Pro `ori_mmlu` 0.7; MATH level 1 0.3 and level 2 0.6; Big-Math
  solve rate 0.6–0.8 0.6 and 0.8–1.0 0.3; WebInstruct primary 0.3 and junior high 0.6.
- **Kept only if rule-gradable:**
  - multiple choice with one letter;
  - a gold answer that `math-verify` reads as one real number;
  - WebInstruct yes/no.

  Free text, expressions, lists, matrices, image questions, questions over 6,000 characters and
  duplicates are dropped and counted in `collect.json`.

## Answering and grading

- **Calls:** `router-lab answer --plan "tokendance/hy4-flash@none:3,tokendance/hy4:1"` through
  `https://tokendance.space/gateway/v1`, streamed, at temperature 0.7, `max_tokens` 16384 and
  concurrency 8 (TokenDance allows 10 per user). `reasoning_effort: "none"` was checked to give zero
  reasoning tokens on hy4-flash. hy4 gets no reasoning switch.
- **System prompt,** the same for both tiers:

  ```text
  Think the question through, then give your final answer on its own last line in the form `Answer: <answer>`.
  - Multiple choice: the answer is the letter of the correct option only.
  - Numeric: give just the number, without units or thousands separators; use an exact form such as a fraction or a radical when the question calls for one.
  - Yes/no and other short answers: give the shortest exact answer.
  Write nothing after the Answer line.
  ```

  The user message is the question, with any choices below it as `A. …`.
- **Grading:** the last `Answer:` line is read.
  - Multiple choice is a letter match.
  - Numbers use `math-verify`; WebInstruct floats, percentages and non-mathematics integers also
    match within 1%.
  - Yes/no treats true and false as yes and no.
  - A missing or unreadable answer line is wrong.

## Prices and spend

TokenDance billed rates (`pricing.items` of `https://tokendance.space/portal/api/models/<id>`, read
2026-11-28), CNY per million tokens, flat: hy4 3 input / 0.15 cached / 9 output; hy4-flash
0.25 / 0.01 / 1. Every cost comes from the recorded `usage`.

| Spend | CNY |
| --- | --- |
| hy4 (thinking), including first attempts cut off at 4,096 tokens | 75.17 |
| hy4-flash without thinking | 0.60 |
| hy4-flash with thinking (first pilot, archived, including its cut-off first attempts) | 1.04 |
| **TokenDance total** | **76.80** |
| DeepSeek `deepseek-flash` low/high pilot (off-peak) | 4.76 |
| probes of both gateways | about 0.01 |
| **Total recorded** | **81.57** |

Up to CNY 0.47 more may have been billed for 16 TokenDance requests killed in flight during the
first pilot and never recorded. The project cap was CNY 100.
