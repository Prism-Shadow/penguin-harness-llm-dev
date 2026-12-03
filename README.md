# penguin-harness-llm-dev

**RSI with LlamaFactory: Autonomous Qwen3.5 Post-Training on Domain Tasks.** This repository holds
everything behind the PyTorch Day talk of that name: a dataset, a data pipeline and a
PenguinHarness plugin whose Agent post-trains `Qwen/Qwen3.5-0.8B` with
[LlamaFactory](https://github.com/hiyouga/LlamaFactory) on its own — collect, label, train,
evaluate, deploy, test — without a person in the loop.

## What the system does

The model is trained into a **difficulty router**. A user question goes in; one number in [0, 1]
comes out. A score above the threshold sends the question to the **strong tier**, anything else
to the **cheap tier**. By default the tiers are TokenDance's `hy4-flash` with thinking off and
`hy4` in its default thinking mode, each priced from its own table; DeepSeek V4.1 Flash at
reasoning effort low and high is the other preset. The benefit is measured on questions with
verifiable answers:

- **savings** = cost(always strong) − cost(routed), in CNY and percent;
- the accuracy of each policy — always cheap, always strong, routed, the oracle, random at the
  same strong share — and the routed policy's accuracy delta against always strong, which must
  not be negative;
- the routing AUC, and a threshold sweep that draws the cost–accuracy curve.

The label of a question is the share of three cheap-tier answers that were wrong (0, 0.33, 0.67
or 1). Questions both tiers fail carry no routing signal: they stay out of training and validation
but remain in the test set, so test accuracy and cost are honest. The threshold is tuned on
validation only; the test set is read once.

## What is here

| Path | What it is |
| --- | --- |
| [`data/router-lab/`](data/router-lab/README.md) | The dataset and its card: sources and licences, the sampling, the prompt, the label definition, splits, per-source statistics, spend and baseline metrics, and the pilots that chose the tiers. |
| [`plugins/router-lab/`](plugins/router-lab/README.md) | The Router Lab plugin: a LlamaBoard-style workbench (Data, Train, Evaluate, Deploy & Test), its job runner, and the `router-lab` Agent Skill. |
| [`plugins/router-lab/pipeline/`](plugins/router-lab/pipeline/README.md) | The data pipeline CLI the plugin's jobs run: `router-lab collect`, `answer`, `label`, `evaluate`, `serve`. |

## Install the plugin

The plugin needs a PenguinHarness server on a machine with Docker, NVIDIA GPUs (two for the
default layout: one trains and predicts, one serves), [uv](https://docs.astral.sh/uv/) and the
tiers' provider key in a file of mode 600.

```bash
# from the GitHub Release asset
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/<tag>/penguinharness-router-lab-<version>.tgz

# or from this checkout, linked in place
cd plugins/router-lab && npm install && npm run pack-data && npm run build
penguin plugin link "$PWD"
```

Then create an Agent with the *Router Lab* plugin. Its workbench opens beside the chat; open
**Settings** there to name the key file, the LlamaFactory image and the base model path. On an
RTX 50 series (Blackwell) GPU the workbench builds the image it needs with one action
(**Build image**): the official LlamaFactory image predates those GPUs, so the build adds a torch
built for CUDA 12.8.

## How the Agent runs the loop

Send the Agent one message:

> Train the difficulty router on the bundled dataset, improve it on validation if needed, evaluate
> on test, deploy it, and report the cost savings.

Guided by the `router-lab` Skill, it checks the environment, starts from the bundled dataset,
trains a LoRA baseline (rank 64, the binary target) in a LlamaFactory container (keeping the half-epoch checkpoint
with the best validation AUC), scores the validation and test splits, and evaluates on validation. The
score is the expected value over the four label strings under the fine-tuned model, by teacher
forcing. If the router separates poorly, overfits or saves little, it changes one thing —
epochs, learning rate, full or LoRA, label balancing, the threshold — and retrains, for at most
three rounds, logging each round's validation numbers. Then it evaluates the chosen checkpoint on
test once, deploys it (the scorer in the LlamaFactory image behind the pipeline's routing
gateway), asks a few live questions and reports the savings and the accuracy delta in a table.

Every step is also a button in the workbench, for doing it by hand.

## Where the data is

- The committed dataset: [`data/router-lab/`](data/router-lab/README.md).
- The plugin bundles a snapshot of it (`plugins/router-lab/data/`, made by `npm run pack-data`),
  so the workbench can start from it offline.
- Runs the workbench makes live in its own data folder (Settings › Dataset folder).
