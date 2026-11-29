# Router Lab

`@penguinharness/router-lab` is a PenguinHarness plugin. It trains `Qwen/Qwen3.5-0.8B` with
[LlamaFactory](https://github.com/hiyouga/LlamaFactory) into a **difficulty router**: a question
goes in, a score in [0, 1] comes out, and a score above the threshold sends the question to the
**strong tier** while the rest go to the **cheap tier**. By default the tiers are TokenDance's
`hy4-flash` with thinking off and `hy4` in its default thinking mode, each priced from its own
table; the other preset is DeepSeek V4.1 Flash at `reasoning_effort` low and high. The workbench
measures what routing saves against always using the strong tier, on questions with verifiable
answers, and checks that accuracy does not drop.

The router answers one of three targets (`target`): the label strings `0.00`, `0.33`, `0.67` and
`1.00`; the count of the cheap tier's three samples that were wrong (one token, `0`–`3`); or
`binary`, `1` when at least one (`binaryCut` 1) or two were wrong (one token). The score is the
expected value over the target's answers: a label string's probability is that of the whole
sequence up to and including its end-of-turn token; a single-token answer's is read from the first
answer token. Renormalised over the answers, these weight their values (`k/3` for the count, 0 or
1 for binary). The default is `binary` at a cut of 1. It is deterministic and continuous, and the same in
prediction and in the deployed router. Greedy generation of the answer is kept as a second
readout, for comparison only (`predict {"mode":"generate"}`, evaluated with
`{"readout":"generate"}`).

A training run with a validation split saves a checkpoint every half epoch. After training, the
scorer scores each on the validation split and keeps the one with the best validation AUC (a tie
goes to the lower validation loss), not the last. The Train tab lists each checkpoint's validation
AUC and loss. The validation loss stays the overfitting signal.

A test evaluation also reports the operating curve on test: the accuracy and savings at each
threshold, with the validation-tuned threshold (the result) and, for reference only, the cheapest
threshold whose test accuracy reaches always the strong tier's, which is chosen on test.

The plugin carries:

| Part | What it is |
| --- | --- |
| `workbenches/router_lab/` | The workbench: a handler that runs every step as a job, and a four-tab page laid out like LlamaBoard: Data, Train, Evaluate, Deploy & Test. |
| `skills/router-lab/` | The Agent Skill that drives the whole loop through the workbench's API: data, a baseline, up to three rounds of improvement on validation, one test evaluation, deployment and a report. |
| `pipeline/` | The Python CLI (`router-lab collect | answer | label | evaluate | serve`) the jobs run. |
| `tools/score.py` | The router's scorer: the expected-value score by teacher forcing, run inside the LlamaFactory image for prediction and as the router's server. |
| `tools/replay.py` | A live replay of test questions through the deployed gateway, graded by the pipeline's graders. |
| `data/` | The bundled dataset snapshot (the LlamaFactory files, outcomes, stats and dataset card), copied from the repository's `data/router-lab/` by `npm run pack-data`. |

## Requirements

The server that runs the workbench needs:

- Docker with the NVIDIA runtime, and the LlamaFactory image (the **Settings** dialog names it);
- two GPUs for the default layout: GPU 0 trains and predicts, GPU 1 serves the router;
- [uv](https://docs.astral.sh/uv/) on `PATH` or in `~/.local/bin`;
- the base model on disk (the default path is set in the settings; the Hub id is the fallback);
- the provider's key (TokenDance by default) in a file of mode 600, named in the tiers' settings.
  Only its path ever reaches the workbench: the pipeline reads the file, and the key is never
  sent to the browser, put on a command line or written to a log.

## Install

From a GitHub Release asset:

```bash
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/<tag>/penguinharness-router-lab-<version>.tgz
```

Or from a checkout, as a link (the directory is loaded in place):

```bash
cd plugins/router-lab
npm install
npm run pack-data        # bundles ../../data/router-lab into data/
npm run build            # writes ifaces.json
penguin plugin link "$PWD"
```

Then create an Agent with the plugin (**Agents → New Agent**, pick *Router Lab*), or install it on
an existing Agent from the **Plugins** page. Its workbench appears as the *Router Lab* tab beside
the chat and on the App Center. Open **Settings** in the workbench and set, for your machine, the
tiers' key file, the image and the base model path. The tiers (provider, base URL, model,
reasoning effort, key file, prices) are settings too.

## How the Agent runs the loop

Ask the Agent, in a new chat:

> Train the difficulty router on the bundled dataset, improve it on validation if needed, evaluate
> on test, deploy it, and report the cost savings.

The `router-lab` Skill has it check the environment (`GET /doctor`), start from the bundled
dataset, train the baseline (LoRA at rank 64 on the binary target, the best configuration on
validation in a sweep on dataset v1.1), predict validation and test, and evaluate on
validation. It then changes one thing at a time — epochs, learning rate, full or LoRA, label
balancing, the threshold — for at most three rounds, reading the loss curve as well as the
routing numbers and keeping a log of each round's validation numbers. The test
split is read once, for the chosen checkpoint. Then it deploys the router, asks the playground a
few questions and reports a table of accuracy and cost for always cheap, always strong, routed and
the oracle.

## Jobs

| Kind | Runs as | Where |
| --- | --- | --- |
| `collect`, `answer`, `label`, `evaluate` | `uv run --project pipeline router-lab <command>` | a detached process |
| `train` | `llamafactory-cli train <yaml>` | container `router-lab-train-<run>-<job>` on the train GPU |
| `predict` | `python score.py predict` (greedy: `llamafactory-cli train <yaml>` with `do_predict`) | container `router-lab-predict-<run>-<job>` on the train GPU |
| `api` | `python score.py serve`, OpenAI-shaped: the score as the message content | container on the serve GPU, port 18601 on 127.0.0.1 |
| `serve` | `router-lab serve` (the OpenAI-compatible gateway) | a detached process, port 18600 on 127.0.0.1 |
| `replay` | `tools/replay.py` through the gateway | a detached process |

A job's record (`{id, kind, run, container | pid, status, startedAt, args}`) lives in the
workbench's state, and its log, events and exit code in its folder under the workbench's data
directory. Every status read reconciles the running records with the machine (`docker inspect`,
or the pid and the exit file the job's script writes), so a reload, a code change or a server
restart re-attaches to whatever still runs. One job holds a GPU at a time.

## The API

Every route is under the workbench's `api/`; the Skill's `SKILL.md` has the full table with
bodies and answers. A refusal is `{"error": {"code", "message", "next"}}`.

## Development

```bash
npm install
npm run build      # ifaces.json
npm test           # vitest: the job runner, the routes, the package
npm run typecheck  # src/ and the workbench handler (against test/fixtures/plugin.d.ts)
```

The workbench's TypeScript is compiled by the PenguinHarness server that loads it; the fixture
`test/fixtures/plugin.d.ts` is the `.harness/plugin.d.ts` such a server wrote.
