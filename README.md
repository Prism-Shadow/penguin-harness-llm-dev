# penguin-harness-llm-dev

LLM experiments behind PenguinHarness talks and posts, one project per directory. Each project has
its own README, code, data and results, and can be reproduced on its own.

| Project | What it is |
| --- | --- |
| [`router-lab/`](router-lab/README.md) | **RSI with LlamaFactory: Autonomous Qwen3.5 Post-Training on Domain Tasks** (PyTorch Day). A `Qwen/Qwen3.5-0.8B` difficulty router fine-tuned with LlamaFactory that sends each question to hy4 (thinking) or hy4-flash (no thinking): dataset v1.1, the pipeline, the 14-run sweep and its results, with three reproduction levels. |

| Plugin | What it is |
| --- | --- |
| [`plugins/use-llamafactory/`](plugins/use-llamafactory/README.md) | `@penguinharness/use-llamafactory`: a LlamaFactory training app — start runs from a form AI can fill, follow every run with its curves, results and logs, have AI read a failure, retrain with a change, let AI tune a finished run's learning rate in two RSI rounds — and a Skill with which the Agent fine-tunes, evaluates, merges and serves models with `llamafactory-cli` itself. |

The code is Apache-2.0 ([`LICENSE`](LICENSE)); each project's README names its data licences.
