# @penguinharness/use-llamafactory

[LlamaFactory](https://github.com/hiyouga/LlamaFactory) for PenguinHarness. The Agent fine-tunes,
evaluates, merges and serves models with `llamafactory-cli` itself, and a read-only workbench in
the style of LlamaBoard shows what its runs write: the runs, their loss curves, configs, results
and logs.

- **The Skill `use-llamafactory`** teaches the Agent the whole loop: find the runs folder, check
  the machine (the local CLI, or Docker with the official image, or a CUDA 12.8 image for RTX 50xx
  / Blackwell GPUs built from the Dockerfile it ships), write a plain LlamaFactory YAML whose
  `output_dir` is a folder under the runs root and whose `model_name_or_path` is a Hugging Face id
  (LlamaFactory downloads the model; mirrors go through `HF_ENDPOINT` / `USE_MODELSCOPE_HUB`),
  launch the run in the background, follow it, and read its failures. Its helper,
  `scripts/lf.mjs`, reads the workbench (`paths`, `runs`, `run`, `log`, `watch`) and checks the
  machine (`check`).
- **The workbench `llamaboard`** (the *LlamaFactory* tab) lists every LlamaFactory `output_dir`
  under `<workbench data>/runs/` and shows, per run: Runs (model, stage, method, status, step,
  latest loss, best eval loss), Curves (training loss, eval loss, learning rate and gradient norm,
  smoothed, several runs overlaid), Config (the run's `config.yaml`), Results (the metrics files
  and the first rows of `generated_predictions.jsonl`) and Log (the end of `running_log.txt`). It
  polls while the page is visible.

Screenshots of the workbench with real Qwen3.5-0.8B LoRA runs are in
[`docs/screenshots/`](docs/screenshots/).

## What it does and does not do

The workbench only reads. Its handler is a small file server over its own data folder, because
the host has no file API: it answers `GET` only, launches no jobs, spawns no processes, never
touches Docker, and refuses links and anything outside its runs root. Every run is started by the
Agent from its own shell, so what the Agent runs — Docker containers on your GPUs, model and
dataset downloads from Hugging Face or ModelScope — happens with the Agent's permissions and your
approval settings.

A run's status comes from its files: an exit marker the Skill's launch command appends to
`running_log.txt`, LlamaFactory's results files, an error at the end of the log, or how long the
run has been quiet (`running`, `done`, `failed`, `stopped`).

## Install

```bash
# from the GitHub Release asset
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.1.0/penguinharness-use-llamafactory-0.1.0.tgz

# or from this checkout
cd plugins/use-llamafactory && npm ci && npm run build
penguin plugin install "$PWD"
```

Then install it on an Agent from the **Plugins** page. Ask, for example: “Fine-tune
Qwen/Qwen3.5-0.8B with LoRA on LlamaFactory's alpaca_en_demo dataset for 30 steps.”

The machine needs NVIDIA GPUs and either `llamafactory-cli` or Docker with the NVIDIA runtime.

## Develop

```bash
npm ci
npm run build        # writes ifaces.json
npm run typecheck    # the declaration (tsconfig.json) and the handler with the tests (tsconfig.workbench.json)
PENGUIN_HARNESS_DIR=/path/to/penguin-harness npm test
```

The pages under `workbenches/llamaboard/ui/` are TSX that the PenguinHarness server type-checks
and serves with React and its own components when it loads the workbench; a load error lands in
the workbench's `.build/status.json`. `PENGUIN_HARNESS_DIR` names a harness checkout whose
`@prismshadow/skills` (private to that repository) validates the Skill; without it that one test
is skipped.

## License

Apache-2.0.
