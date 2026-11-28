# Router Lab pipeline

Builds the data for a difficulty router between TokenDance `hy4-flash` and `hy4`, evaluates routing
policies on recorded outcomes, and serves an OpenAI-compatible routing gateway.

```sh
uv run --project plugins/router-lab/pipeline router-lab <command> ...
```

Python 3.11 or newer; the dependencies are pinned in `pyproject.toml` and `uv.lock`.

## Commands

Every command writes JSON lines to stdout: `{"event":"progress","stage":...}` while working,
`{"event":"log","message":...}` as needed, and exactly one final `{"event":"done",...}` or
`{"event":"error","message":...}`. Each event also carries `"command"`. Human-readable text goes to
stderr. The exit code is 0 only on `done`. Every command can be rerun on the same run directory: it
skips finished work.

| Command | What it does |
| --- | --- |
| `collect --run R --size 1500 --seed 0 [--mix JSON\|path]` | Samples `R/candidates.jsonl` from the Hugging Face Hub. Reads `HF_HOME` and `HF_ENDPOINT` from the environment. |
| `answer --run R --key-file K --budget-cny 100 [--plan "hy4-flash:3,hy4:1"] [--concurrency 8] [--limit N] [--max-tokens 4096] [--redo-truncated]` | Calls the gateway and appends `R/answers.jsonl`; raw responses go to `R/raw/`. The key file can also come from `TOKENDANCE_KEY_FILE`. `--redo-truncated` re-asks calls cut off at a smaller `--max-tokens` (a call that stopped on its own would not change under a larger cap). |
| `regrade --run R` | Rewrites `correct` in `answers.jsonl` with the current graders; no calls. |
| `label --run R [--val-frac 0.1] [--test-size 300] [--seed 0]` | Writes `labeled.jsonl`, `llamafactory/`, `outcomes_test.jsonl`, `outcomes_val.jsonl` and `stats.json`. |
| `evaluate --run R --predictions P --out M [--threshold 0.5 \| --tune-on val] [--val-predictions V] [--max-acc-drop 0]` | Replays outcomes under each policy and writes metrics. |
| `baseline --run R --kind zero\|one\|labels --out P` | Writes trivial predictions for val and test, to sanity-check `evaluate`. |
| `serve --port P --router-url U --key-file K [--threshold 0.5] [--host 127.0.0.1] [--router-model router]` | The routing gateway. |

### Final events

- `collect`: `candidates`, `by_source`, `by_answer_type`, `examined`, `dropped` (per source and
  reason), and `skipped: true` when the file already matched the arguments.
- `answer`: `calls_planned`, `calls_new`, `calls_failed`, `calls_rejected`, `calls_superseded`,
  `items_complete`, `items_total`, `spend_cny` (superseded calls included), `spend_new_cny`, `budget_cny`. Progress events carry `done`, `total`,
  `spend_cny`, `reserved_cny` and `budget_cny`. Errors use the same fields: `message` is `budget`
  when the next call could cross the budget, `aborted` on SIGTERM/SIGINT (calls in flight are still
  recorded), and `incomplete: ...` when calls failed after retries. A rerun resumes in every case.
  Retries are reported at most every 30 s as `{"event":"log","retries":{reason: n},"retries_total":n}`.
- `regrade`: `calls`, `changed_to_correct`, `changed_to_wrong`.
- `label`: `splits`, `excluded`, `label_hist`, `gates`, `spend_cny`, `projected_total_cny`, `stats`.
- `evaluate`: `out`, `threshold`, `threshold_from`, `n`, `auc`, `savings_cny`, `savings_pct`,
  `accuracy_delta_vs_hy4`, `hy4_share`, and `accuracy` / `cost_cny` per policy.
- `serve`: one `progress` event with `stage: "listening"` and `url` once it accepts requests, a `log`
  event per request (model, score, costs; never the question or the key), and `done` with the
  cumulative stats after SIGTERM.

## Files in a run directory

| File | Content |
| --- | --- |
| `candidates.jsonl` | `{id, source, subject, difficulty_hint?, question, choices?, answer, answer_type: "mc"\|"numeric"\|"short", license, rel_tol?}` |
| `collect.json` | The collect arguments and summary (used to skip an identical rerun). |
| `answers.jsonl` | One line per call: `{id, model, sample, final_answer, correct, usage: {prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens}, cost_cny, latency_ms, finish_reason, attempts, max_tokens, error?}` |
| `answers.superseded.jsonl` | Calls replaced by `--redo-truncated`; their spend still counts in the budget and in `stats.json`. |
| `answer.json` | The sampling settings of the last `answer` run. |
| `raw/<model>/<id>.s<sample>.json` | The full response, reasoning included. Not committed. |
| `labeled.jsonl` | `{id, source, flash_correct, hy4_correct, difficulty, split, excluded_reason?}` |
| `llamafactory/` | `dataset_info.json` and `router_{train,val,test}.json` (alpaca rows plus an `id`). |
| `outcomes_test.jsonl`, `outcomes_val.jsonl` | `{id, source, flash: {correct, cost_cny}, hy4: {correct, cost_cny}}` |
| `stats.json` | Per-source and per-model accuracy, tokens, truncation and format misses; the label histogram; splits; spend; the data gates; the spend projection. |
| `predictions/<name>.jsonl` | `{id, score}`; may hold val and test ids together. |
| `metrics/<name>.json` | Policies, savings, AUC, the threshold sweep, a per-source table, and the tuning record. |

## Definitions

- `flash_correct` is the number of correct `hy4-flash` samples (0 to 3);
  `difficulty = (3 - flash_correct) / 3`, written with two decimals (`0.00`, `0.33`, `0.67`, `1.00`).
- An item both models fail (`hy4_correct` false, `flash_correct` 0) gets
  `excluded_reason: "both_wrong"`: it never enters train or val, but the test sample is drawn from all
  complete items, so such an item can have `split: "test"`. An excluded item outside test has
  `split: null`. `unanswered` and `call_error` items are outside every split.
- `label` re-grades every recorded `final_answer` with the current graders.
- The router's training row is `instruction` = the router prompt and `input` = the question as the
  answering models saw it (choices rendered as `A. ...`). LlamaFactory joins them as
  `instruction + "\n" + input`, and `serve` sends the router exactly that.
- Evaluation uses the first `hy4-flash` sample as the all-flash outcome. Savings are
  `cost(all-hy4) - cost(policy)`. AUC treats "the first flash sample is wrong" as positive. The
  router's own inference cost is not counted. Tuning reads validation only.

## The gateway

Calls stream (`stream_options.include_usage`), so a request the gateway holds without answering is
noticed after 120 s of silence and retried; 429 and 5xx replies back off exponentially (up to 60 s,
8 attempts). TokenDance allows 10 concurrent requests per user, so keep `--concurrency` at 8 or
below when anything else shares the key.

## Prices

`src/router_lab/prices.py` holds the TokenDance billed rates (CNY per million tokens, read
2026-11-28 from `https://tokendance.space/portal/api/models/<id>`, field `pricing.items`). Every cost
is computed from the recorded `usage`.

## Tests

```sh
uv run --project plugins/router-lab/pipeline pytest
```

The tests use local HTTP fakes for the gateway, the router model and the upstream, and a fake row
loader for the Hub; no test calls a real service.
