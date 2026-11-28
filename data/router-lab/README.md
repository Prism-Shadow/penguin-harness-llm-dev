# Router Lab dataset: candidates and pilot findings

**Status:** no labeled dataset yet. Both pilots failed the data gates, so the full labeling run has
not been made. This directory holds the 1,500-question candidate pool and both pilots' recorded
answers and statistics. The pilots are the evidence for the next choice of tiers.

The router is trained to predict how often a **cheap** tier fails a question, so that hard questions
go to a **strong** tier. It only pays off when the strong tier gets right a good share of what the
cheap tier gets wrong. The plan sets two gates on a 150-question pilot:

- **cheap wrong at least once (of 3 samples) and strong right:** at least 25%;
- **cheap always right:** at most 65%.

## Files

| Path | Content |
| --- | --- |
| `candidates.jsonl` | 1,500 candidates from `router-lab collect --size 1500 --seed 0` (default mix). The pilots used the first 150 (25 per source). |
| `pilots/tokendance-hy4-flash-vs-hy4/` | TokenDance `hy4-flash` ×3 vs `hy4` ×1, both in their default (thinking) mode, at `max_tokens` 16384: `answers.jsonl`, `answers.superseded.jsonl` (first attempts cut off at 4096), `stats.json`. |
| `pilots/deepseek-flash-low-vs-high/` | DeepSeek `deepseek-flash` with `reasoning_effort: "low"` ×3 vs `"high"` ×1, at `max_tokens` 32768: `answers.jsonl`, `answer.json` (the settings), `stats.json`. |

The answer files hold final answers, usage and cost; the full reasoning text is not committed.

## Pilot 1: TokenDance hy4-flash vs hy4, both thinking

| Source | hy4-flash 1st-sample acc. | flash 3/3 | flash 0/3 | flash mixed | hy4 acc. | flash wrong & hy4 right | hy4 wrong & flash right | flash / hy4 completion tokens | hy4 truncated | CNY per item |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| supergpqa | 72% | 64% | 28% | 8% | 56% | 8% | 20% | 3112 / 8016 | 32% | 0.083 |
| mmlu_pro | 92% | 92% | 4% | 4% | 96% | 4% | 0% | 724 / 2260 | 0% | 0.023 |
| math500 | 100% | 100% | 0% | 0% | 100% | 0% | 0% | 887 / 2210 | 0% | 0.023 |
| aime2025 | 100% | 100% | 0% | 0% | 80% | 0% | 20% | 4168 / 7730 | 20% | 0.083 |
| bigmath | 88% | 88% | 8% | 4% | 88% | 0% | 0% | 1654 / 3895 | 4% | 0.041 |
| webinstruct | 76% | 68% | 24% | 8% | 64% | 8% | 12% | 2162 / 6232 | 12% | 0.063 |
| **all (150)** | **88%** | **85%** | 11% | 4% | **81%** | **3%** | 9% | 2118 / 5057 | 11% | 0.053 |

Gates: 3.3% (needs ≥ 25%) and 85% (needs ≤ 65%). **Both fail.** With thinking on, hy4-flash matched or
beat hy4: hy4 thought about 2.4 times as long and still ran out of its 16,384-token budget on 11% of
calls. At 4,096 tokens, 37% of hy4 calls had been cut off. Spend: CNY 8.63, plus up to CNY 0.47 for
16 requests killed in flight and never recorded.

## Pilot 2: DeepSeek deepseek-flash, reasoning effort low vs high

| Source | low 1st-sample acc. | low 3/3 | low 0/3 | low mixed | high acc. | low wrong & high right | high wrong & low right | low / high reasoning tokens | high truncated | CNY per item (list / paid) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| supergpqa | 56% | 52% | 20% | 28% | 60% | 12% | 8% | 2862 / 4024 | 4% | 0.103 / 0.052 |
| mmlu_pro | 96% | 96% | 4% | 0% | 92% | 0% | 4% | 272 / 282 | 0% | 0.011 / 0.006 |
| math500 | 100% | 96% | 0% | 4% | 100% | 4% | 0% | 525 / 626 | 0% | 0.021 / 0.010 |
| aime2025 | 96% | 92% | 0% | 8% | 100% | 8% | 0% | 4243 / 4291 | 0% | 0.141 / 0.070 |
| bigmath | 88% | 88% | 12% | 0% | 88% | 0% | 0% | 1405 / 1490 | 0% | 0.048 / 0.024 |
| webinstruct | 76% | 72% | 20% | 8% | 64% | 0% | 12% | 1508 / 2157 | 0% | 0.056 / 0.028 |
| **all (150)** | **85%** | **83%** | 9% | 8% | **84%** | **4%** | 4% | 1803 / 2145 | 1% | 0.064 / 0.032 |

Gates: 4.0% (needs ≥ 25%) and 83% (needs ≤ 65%). **Both fail.** Low and high effort behave almost
the same on these questions:
- they spend almost the same reasoning (a high call costs 1.19 times a low call);
- they agree on the final answer for 123 of the 150 items;
- high fixes 6 items that low gets wrong, but misses 12 that low gets right.

No slice clears the first gate: AIME 2/25, MATH level 5 1/8, Big-Math with a Llama-8B solve rate
under 0.2 0/11, SuperGPQA hard 0/6. Low fails at least once on only 17% of items, so even a perfect
strong tier would stay below 25%. Spend: CNY 4.76 paid (every call was off-peak), CNY 9.52 at list
price.

## What the pilots show

A router between two tiers that both reason pays off only when the strong tier is clearly stronger.
Here it was not. hy4-flash with thinking is as accurate as hy4. Effort tiers of one model barely
differ: `deepseek-flash` at low effort is as accurate as at high effort. In both cases "cheap wrong,
strong right" stays at 3–4%. The gap a router can exploit appears against a cheap tier that does
**not** think.

The chosen tiers are therefore **hy4-flash with thinking off** (`reasoning_effort: "none"`) as the
cheap tier against **hy4 in its default thinking mode** as the strong tier. That pilot reuses these
candidates and the 150 hy4 answers from pilot 1 (same model, mode, prompt and `max_tokens`); only
the no-think hy4-flash calls are new.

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
annuity-due payment whose gold is the ordinary-annuity value.

## Sampling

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
  duplicates are dropped and counted.
- **Order:** sources interleave round-robin, so any prefix of `candidates.jsonl` is a stratified
  sample.

## Prompt and grading

Every model gets the same system prompt:

```text
Think the question through, then give your final answer on its own last line in the form `Answer: <answer>`.
- Multiple choice: the answer is the letter of the correct option only.
- Numeric: give just the number, without units or thousands separators; use an exact form such as a fraction or a radical when the question calls for one.
- Yes/no and other short answers: give the shortest exact answer.
Write nothing after the Answer line.
```

The user message is the question, with any choices below it as `A. …`. Grading uses no LLM judge:
- the last `Answer:` line is read;
- multiple choice is a letter match;
- numbers use `math-verify`; WebInstruct floats, percentages and non-mathematics integers also match
  within 1%;
- yes/no treats true and false as yes and no;
- a missing or unreadable answer line, including a truncated reply, is wrong.

All calls use temperature 0.7.

## Prices and the tariff convention

CNY per million tokens; every cost comes from the recorded `usage`.

| Model | Input | Cached input | Output | Source (read 2026-11-28) |
| --- | --- | --- | --- | --- |
| `deepseek-flash`, peak | 2 | 0.04 | 8 | `https://api-docs.deepseek.com/zh-cn/quick_start/pricing` |
| `deepseek-flash`, off-peak | 1 | 0.02 | 4 | same |
| `hy4` | 3 | 0.15 | 9 | `https://tokendance.space/portal/api/models/hy4`, `pricing.items` |
| `hy4-flash` | 0.25 | 0.01 | 1 | `https://tokendance.space/portal/api/models/hy4-flash`, `pricing.items` |

DeepSeek's peak is Beijing time, Monday to Friday, 9:00–12:00 and 14:00–18:00 outside public
holidays. Each answer records the `tariff` in force when it was sent and `cost_paid_cny` at that
tariff, which is what the budget counts. `cost_cny` is the list (peak) price, and every reported cost
and saving uses it. Off-peak halves both sides of a comparison and leaves percentages unchanged.

## Spend

| Provider | Paid (CNY) | At list price (CNY) |
| --- | --- | --- |
| TokenDance (probes and pilot 1, including first attempts cut off at 4096) | 8.64 (+ up to 0.47 unrecorded) | 8.64 |
| DeepSeek (probes and pilot 2) | 4.76 | 9.52 |
| **Total** | **13.40** (+ up to 0.47) | 18.16 |
