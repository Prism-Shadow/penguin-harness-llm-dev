# Router Lab pipeline and scripts

The `router-lab` CLI builds the data for a difficulty router between a **cheap** and a **strong**
model tier, evaluates routing policies on recorded outcomes, serves an OpenAI-compatible routing
gateway, and drives the reproduction. The scripts in this directory wrap it with the settings in
`configs/`:

| Script | Level | What it does |
| --- | --- | --- |
| `00_collect.sh <run>` | L2 | samples the candidate questions (`configs/data/collect.yaml`) |
| `01_answer.sh <run>` | L2 | asks both tiers and records answers and cost, about CNY 80; `DRY_RUN=1` prints the calls and the cost estimate only |
| `02_label.sh <run>` | L2 | labels, splits, LlamaFactory files and outcomes (`configs/data/label.yaml`) |
| `03_train.sh <config>` | L1 | the same as `reproduce_train.sh` |
| `04_evaluate.sh <config> <output_dir> [work]` | L1 | keeps the best checkpoint by validation AUC, scores validation and test, evaluates; prints one JSON line (the rerun beside the committed numbers) |
| `05_serve.sh <config> <output_dir> <threshold>` | – | the scorer and the routing gateway; answers are paid calls |
| `reproduce_tables.sh` | L0 | rebuilds `results/` from the released predictions, byte for byte |
| `reproduce_train.sh <config> [work]` | L1 | retrains one config in the LlamaFactory image and compares with `results/sweep.json` |
| `subset_test.sh [size] [seed]` | L0 | draws the smoke test set from the 300 test questions (default 50, seed 0: `router_test_50`), byte for byte |

```sh
uv run --project router-lab router-lab <command> ...
```

Python 3.11 or newer; the dependencies are pinned in `pyproject.toml` and `uv.lock`.

The L1 scripts read their settings from the environment (`_lib.sh`): `GPU` (default 0), `IMAGE`,
`HF_HOME`, `HF_ENDPOINT`, `HTTPS_PROXY`, `HF_HUB_OFFLINE`, and `TEST_SET`.

## The smoke test set: `TEST_SET=router_test_50`

`04_evaluate.sh` and `reproduce_train.sh` score and evaluate the 300 test questions (`router_test`)
by default. With `TEST_SET=router_test_50` they score and evaluate only the 50 questions of the smoke
set instead, and compare with the committed numbers for the same 50 (`results/test_50.json`):

```sh
TEST_SET=router_test_50 GPU=1 router-lab/scripts/04_evaluate.sh router-lab/configs/train/s-lora16.yaml <output_dir>
```

- The threshold is still tuned on the 200 validation questions, so it is the same for both test sets.
- The default work directory becomes `work/<config name>.router_test_50`, so a job prepared for one
  test set is never reused for the other. `repro collect` refuses a work directory prepared for
  another test set.
- The subset follows the strata the 300 were drawn by: difficulty label, strong-tier correctness
  and source. A table with those three as rows (label, correctness) and columns (source) is rounded
  to 50 by controlled rounding: each row, source and cell gets the floor or the ceiling of its
  proportional share. Within a cell the questions are taken in a seeded shuffle of their ids.
- It is a smoke set: its 95% intervals are about 2.7 times as wide as the 300's
  (`results/test_50.md`, rebuilt by `reproduce_tables.sh`).

## Tiers and providers

A tier is a model spec `[provider/]model[@effort]`:
- `deepseek-flash@low` sends `reasoning_effort: "low"`;
- a spec without `@effort` sends no reasoning switch, so the model runs in its default mode.

A plan lists the cheap tier first and the strong tier second, with sample counts. The default is
`tokendance/hy4-flash@none:3,tokendance/hy4:1`: hy4-flash with thinking off against hy4 in its
default (thinking) mode. The label is the share of the cheap tier's 3 samples that are wrong.

| Provider | Base URL | Key file | Models |
| --- | --- | --- | --- |
| `deepseek` | `https://api.deepseek.com` | `--key-file deepseek=PATH` or `DEEPSEEK_KEY_FILE` | `deepseek-flash` |
| `tokendance` | `https://tokendance.space/gateway/v1` | `--key-file tokendance=PATH` or `TOKENDANCE_KEY_FILE` | `hy4`, `hy4-flash` |

`--key-file PATH` without a provider applies to every provider in use. `--base-url` overrides an
endpoint the same way. A key is read only from its file and placed only in the Authorization header.

## Commands

Every command writes JSON lines to stdout: `{"event":"progress","stage":...}` while working,
`{"event":"log","message":...}` as needed, and exactly one final `{"event":"done",...}` or
`{"event":"error","message":...}`. Each event also carries `"command"`. Human-readable text goes to
stderr. The exit code is 0 only on `done`. Every command can be rerun on the same run directory: it
skips finished work.

| Command | What it does |
| --- | --- |
| `collect --run R --size 1500 --seed 0 [--mix JSON\|path]` | Samples `R/candidates.jsonl` from the Hugging Face Hub. Reads `HF_HOME` and `HF_ENDPOINT` from the environment. |
| `answer --run R --key-file K --budget-cny 90 [--plan ...] [--concurrency 8] [--limit N] [--max-tokens 16384] [--redo-truncated]` | Calls the tiers and appends `R/answers.jsonl`; raw responses go to `R/raw/`. `--budget-cny` caps the paid spend of the plan's providers. `--redo-truncated` re-asks calls cut off at a smaller `--max-tokens`. |
| `label --run R [--val-frac 0.1] [--test-size 300] [--seed 0] [--plan ...]` | Writes `labeled.jsonl`, `llamafactory/`, `outcomes_test.jsonl`, `outcomes_val.jsonl` and `stats.json`. The tiers default to the run's `answer.json`. |
| `evaluate --run R --predictions P --out M [--threshold 0.5 \| --tune-on val] [--val-predictions V] [--max-acc-drop 0]` | Replays outcomes under each policy and writes metrics. |
| `baseline --run R --kind zero\|one\|labels --out P` | Writes trivial predictions for val and test, to sanity-check `evaluate`. |
| `regrade --run R` | Rewrites `correct` in `answers.jsonl` with the current graders; no calls. |
| `serve --port P --router-url U --key-file K [--cheap-model tokendance/hy4-flash@none] [--strong-model tokendance/hy4] [--threshold 0.5] [--host 127.0.0.1] [--router-model router] [--strong-cost-ratio R]` | The routing gateway. |
| `answer --run R --budget-cny B --dry-run [--price-reference answers.jsonl]` | The plan's calls and their cost: the worst case the budget guard reserves against, and the expected figure at the mean recorded cost per call. Reads no key and sends nothing. |
| `derive --run R --config C` | Writes the derived training copies a training config's `# router-lab:` header names (another target, rare labels repeated) beside the run's splits. |
| `tables [--project .]` | Rebuilds `results/metrics/`, the main and sweep tables, the figure and the smoke-set tables (`results/test_50.{json,md}`) from `results/predictions/` (L0). |
| `repro prepare\|collect\|report --config C --work W [--checkpoint O] [--test-set router_test]` | The steps of `reproduce_train.sh` and `04_evaluate.sh` around the LlamaFactory image (L1); `--test-set router_test_50` scores and evaluates the smoke set. |
| `subset --run R [--size 50] [--seed 0] [--of router_test] [--name N]` | Draws a stratified subset of a test set: `llamafactory/<N>.json` with its `dataset_info.json` entry, `outcomes_<N without router_>.jsonl` and `subset_<N without router_>.json`. `N` defaults to `<of>_<size>`. |
| `config-args C` | Prints a `configs/` YAML mapping as command-line flags, for the scripts. |

TokenDance allows 10 concurrent requests per user, so keep `--concurrency` at 8 or below for its
models. DeepSeek accepts 32 or more.

### Final events

- `collect`: `candidates`, `by_source`, `by_answer_type`, `examined`, `dropped` (per source and
  reason), and `skipped: true` when the file already matched the arguments.
- `answer`: `calls_planned`, `calls_new`, `calls_failed`, `calls_rejected`, `calls_superseded`,
  `items_complete`, `items_total`, `spend_cny` (paid, this plan's providers), `spend_new_cny`,
  `spend_new_list_cny`, `budget_cny`.
  - Progress events carry `done`, `total`, `spend_cny`, `reserved_cny` and `budget_cny`.
  - Errors carry the same fields. `message` is `budget` when the next call could cross the budget,
    `aborted` on SIGTERM/SIGINT (calls in flight are still recorded), and `incomplete: ...` when
    calls failed after retries. A rerun resumes in every case.
  - Retries are reported at most every 30 s as `{"event":"log","retries":{reason: n},"retries_total":n}`.
- `label`: `splits`, `excluded`, `label_hist`, `gates`, `spend_cny`, `projection`, `stats`.
- `evaluate`: `out`, `threshold`, `threshold_from`, `n`, `auc`, `savings_cny`, `savings_pct`,
  `accuracy_delta_vs_strong`, `strong_share`, and `accuracy` / `cost_cny` per policy.
- `regrade`: `calls`, `changed_to_correct`, `changed_to_wrong`.
- `subset`: `name`, `size`, `seed`, `strata`, `label_mix`, `strong_mix`, `source_mix`, `files`.
- `repro report`: `run`, `test_set`, `n`, `rerun`, `committed` (the same run on the same test set) and
  `deviation`.
- `serve`:
  - one `progress` event with `stage: "listening"`, `url` and `tiers` once it accepts requests;
  - a `log` event per request (tier, mode, score and costs, but never the question or a key);
  - `done` with the cumulative stats after SIGTERM.

## Files in a run directory

| File | Content |
| --- | --- |
| `candidates.jsonl` | `{id, source, subject, difficulty_hint?, question, choices?, answer, answer_type: "mc"\|"numeric"\|"short", license, rel_tol?}` |
| `collect.json` | The collect arguments (with a selection version) and summary. |
| `answers.jsonl` | One line per call of the current plan: `{id, provider, model, mode, sample, final_answer, correct, usage: {prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens}, tariff, cost_cny, cost_paid_cny, latency_ms, finish_reason, attempts, max_tokens, error?}`. `cost_cny` is at the list (peak) price; `cost_paid_cny` is at `tariff` (`peak`, `offpeak` or `flat`). |
| `answers.archived.jsonl` | Calls of tiers the current plan does not use, kept as evidence and never labeled. When a later plan uses a tier again, its archived calls that are still valid under the current `max_tokens` move back into `answers.jsonl` with `restored_from`. |
| `answers.superseded.jsonl` | Calls replaced by `--redo-truncated`. |
| `answer.json` | The plan (`provider/model@effort:samples`), the `tiers` with endpoints, temperature and `max_tokens`. |
| `raw/<model>[@<mode>]/<id>.s<sample>.json` | The full response, reasoning included. Not committed. |
| `labeled.jsonl` | `{id, source, cheap_correct, strong_correct, difficulty, split, excluded_reason?}` |
| `llamafactory/` | `dataset_info.json` and `router_{train,val,test}.json` (alpaca rows plus an `id`). |
| `outcomes_test.jsonl`, `outcomes_val.jsonl` | `{id, source, cheap: {correct, cost_cny}, strong: {correct, cost_cny}}`, at list prices. |
| `llamafactory/router_test_50.json`, `outcomes_test_50.jsonl`, `subset_test_50.json` | A subset of the test set (`subset`): its LlamaFactory rows and outcomes, in the full set's order, and the record of the draw (`seed`, `strata`, `allocation`, the label, strong and source mixes against the full set's, every cell, both tiers' accuracy, `ids`). |
| `stats.json` | Per-source and per-tier statistics: accuracy, reasoning and completion tokens, truncation, format misses, tariffs. Also the label histogram, splits, spend (paid and list, per provider), the data gates, `strong_to_cheap_cost_ratio`, and the spend projection. |
| `predictions/<name>.jsonl` | `{id, score}`; may hold val and test ids together. |
| `metrics/<name>.json` | Policies (`all_cheap`, `all_strong`, `routed`, `oracle`, `random`), savings, AUC, the threshold sweep, a per-source table, the tuning record, and the `tiers`. |

The spend accounting rules:
- the budget counts the **paid** spend of the plan's providers, including archived and superseded
  calls;
- every reported cost and saving uses **list** prices, so the figures do not depend on when a run
  happened.

## Definitions

- `cheap_correct` is the number of correct cheap-tier samples (0 to 3);
  `difficulty = (3 - cheap_correct) / 3`, written `0.00`, `0.33`, `0.67` or `1.00`.
- An item both tiers fail (`strong_correct` false, `cheap_correct` 0) gets
  `excluded_reason: "both_wrong"`. It never enters train or val, but the test sample is drawn from
  all complete items, so such an item can have `split: "test"`. An excluded item outside test has
  `split: null`. `unanswered` and `call_error` items are outside every split.
- `label` re-grades every recorded `final_answer` with the current graders.
- The router's training row joins two fields:
  - `instruction` is the router prompt;
  - `input` is the question as the tiers saw it, with choices rendered as `A. ...`.

  LlamaFactory joins them as `instruction + "\n" + input`, and `serve` sends the router exactly that.
- Evaluation uses the cheap tier's first sample as the all-cheap outcome. Savings are
  `cost(all-strong) - cost(policy)` at list prices. AUC treats "the cheap tier's first sample is
  wrong" as positive. The router's own inference cost is not counted.
- Thresholds: `--tune-on val` chooses among the distinct validation scores, 0, 1 and the 0.05 grid,
  using validation outcomes only.
  - The reported test curve (`sweep`) is evaluated at the distinct validation and test scores plus
    0 and 1, capped at about 200 by quantiles.
  - The curve always includes the 0.05 grid; those rows carry `on_grid: true`, so charts stay
    comparable.
  - Test scores only add curve points; they never take part in tuning.
- The gateway forces each request onto its tier's model and effort, whatever the client sent.
  Each tier is priced from its own table. `cost_if_strong_cny` for a cheap-tier answer prices the
  same tokens at the strong tier's rates: a lower bound, because the strong tier also thinks.
  `--strong-cost-ratio` scales it for tiers that share one price table.

## Prices

`src/router_lab/prices.py` holds the price tables and the tariff schedule (CNY per million tokens,
read 2026-11-28):
- DeepSeek peak: 2 input, 0.04 cached, 8 output; off-peak is half. Peak is Beijing time, Monday to
  Friday, 9:00–12:00 and 14:00–18:00 outside public holidays.
- TokenDance (flat, `pricing.items`): hy4 3 / 0.15 / 9; hy4-flash 0.25 / 0.01 / 1.

## The gateway client

Calls stream (`stream_options.include_usage`), so a request the provider holds without answering is
noticed after 120 s of silence and retried. 429 and 5xx replies back off exponentially (up to 60 s,
8 attempts).

## Tests

```sh
uv run --project router-lab pytest
```

The tests use local HTTP fakes for the providers, the router model and the upstream, and a fake row
loader for the Hub; no test calls a real service.


### Ascend NPU (B6 evaluation)

On a machine with no NVIDIA GPU and a mapped Ascend NPU, `04_evaluate.sh`
uses the local LlamaFactory Python environment instead of Docker. Set
`GPU` to the visible logical NPU ID (e.g. `GPU=0` on a single-card container).
A working CANN/PyTorch/torch_npu stack and `llamafactory-cli` on PATH are
required. B6 uses the CLI's Python interpreter. On Linux, `flock` serializes
Ascend evaluations sharing a work directory through the final report. Pass a
separate work directory to evaluate another adapter in parallel.
The command checks an actual NPU tensor operation before scoring
and does not silently fall back to CPU. The NVIDIA Docker route remains
unchanged. The standalone training and serving scripts still use Docker.
