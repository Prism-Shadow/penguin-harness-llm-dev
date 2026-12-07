# @penguinharness/use-llamafactory

[LlamaFactory](https://github.com/hiyouga/LlamaFactory) for PenguinHarness: a training app beside
the chat, and a Skill that lets the Agent drive LlamaFactory itself.

- **The workbench `llamaboard`** (the *LlamaFactory* tab, also on the App Center) is where you
  start runs and follow them:
  - **New run.** Say what you want trained in a sentence and press **Configure with AI**
    (「AI 帮我配置」): the Agent looks at your data and the GPUs and fills the form. Or set it
    yourself — model (a Hugging Face id; LlamaFactory downloads it), dataset, stage (SFT, DPO,
    pre-train), LoRA or full, learning rate, epochs or steps, cutoff, batch and accumulation, an
    eval split, the GPUs and the run name. The template follows the model (Qwen3.5 →
    `qwen3_5` with `enable_thinking: false`). **Advanced** shows the YAML itself: the form and the
    YAML are one config, and the YAML is what is saved. **Start training** checks it, saves it
    as the run's `config.yaml` and starts the run.
  - **Tasks.** Every run under the runs root, newest first — the ones you started here and the
    ones the Agent started from its shell — each on one line with its status (queued, running,
    done, failed, stopped), progress and time left, latest loss and start time, and Stop,
    Retrain and Delete.
  - **A task.** Its curves (training and eval loss, learning rate, gradient norm, smoothed,
    overlaid with other runs), config, results with sample predictions, and log. A failed run
    says what went wrong in plain words; **Let AI look at it** (「让 AI 看看」) has the Agent read
    the log and the config and answer with the cause and a fixed config you take into Retrain
    with one click.
  - **Retrain** opens the form with the run's config under a new name (`<run>-2`, …). Runs are
    never overwritten.
  - **Datasets.** LlamaFactory's demo datasets, and your own: upload a `.json` / `.jsonl` file
    (alpaca, ShareGPT, OpenAI messages, preference pairs or plain text — detected, counted,
    three rows shown, registered in the workbench's `dataset_info.json`), or have the Agent put
    larger files in the workbench's datasets folder.
  - **The environment line** names the GPUs (and which run holds each) and what runs start with.
    When something is missing — no GPU, neither `llamafactory-cli` nor Docker, no image that
    runs on these GPUs — Start is off, the line says what is missing, and **Let AI prepare it**
    (「让 AI 准备环境」) has the Agent pull or build the image.
- **The Skill `use-llamafactory`** teaches the Agent the whole loop from chat: find the runs root
  and the datasets folder, check the machine, write a plain LlamaFactory YAML, launch in the
  background (the local CLI, or Docker — including the CUDA 12.8 image for RTX 50xx / Blackwell
  it ships a Dockerfile for), follow the run, predict, export, serve, and read failures. Its
  runs follow the workbench's conventions, so they show up in the same task list. Its helper
  `scripts/lf.mjs` reads the workbench (`paths`, `runs`, `run`, `log`, `watch`) and checks the
  machine (`check`).

![The launch page filled in by AI](docs/screenshots/launch-ai-zh.png)

| | |
| --- | --- |
| ![Tasks](docs/screenshots/tasks-en.png) | ![Tasks, dark](docs/screenshots/tasks-zh-dark.png) |
| ![A run training](docs/screenshots/running-en-dark.png) | ![Two runs overlaid](docs/screenshots/after-en.png) |
| ![A failure, read by AI](docs/screenshots/failure-zh.png) | ![Retrain](docs/screenshots/retrain-en.png) |

## How runs start

The workbench starts a run itself when you press Start; the Agent is never asked to. It runs
LlamaFactory with `llamafactory-cli` when that is on the server's PATH, and otherwise in Docker
with the NVIDIA runtime — the official `hiyouga/llamafactory` image on GPUs it supports, or on
compute capability 12.x (RTX 50xx, Blackwell) an image whose torch is built for CUDA 12.8 or newer
(it asks each local LlamaFactory image once which torch it carries).

- **Detached.** A Docker run is a `docker run -d` container labelled with its run folder; a CLI
  run is a process group of its own. Either survives a server restart; on its next load the
  workbench checks each against its container or process.
- **Queued.** A GPU is busy while a run of this workbench holds it or any process computes on it.
  A run whose GPUs are busy waits in the queue (kept in the workbench's state) and starts when
  they free — several runs train side by side on different GPUs.
- **Status** comes from the run's files (the exit marker every launch appends to
  `running_log.txt`, LlamaFactory's results files, an error at the end of the log) and from
  whether its container or process is alive.
- **Stop** stops the container (`docker stop`) or signals the process group, and appends a stop
  marker to the log.
- **Models** come from LlamaFactory's own download. Runs share one model cache: the server's
  `HF_HOME` when it has one, else a cache every PenguinHarness on this computer shares. A mirror
  (`HF_ENDPOINT`), ModelScope (`USE_MODELSCOPE_HUB`), a token or a proxy in the server's
  environment reaches the run by name: Docker copies the value from its own environment.

## Safety

The workbench starts programs on your computer when you press Start, and the AI assists run the
Agent with every tool allowed. What keeps that contained:

- **Nothing you type reaches a shell.** Runs start through an argv array, never a command line
  built from input. Both runners run one constant script in the run's folder, which reads the
  run's `config.yaml`. The run name is checked (letters, digits, `.`, `_`, `-`) and GPU indexes
  are integers.
- **The YAML is checked before it is saved.** Only flat `key: value` lines pass — no nested
  mappings, lists, anchors, tags or escapes — so what is checked is what LlamaFactory reads.
  `output_dir` is forced to the run's own folder, `dataset_dir` must be the workbench's datasets
  folder or LlamaFactory's demo data inside the image, the model must be a Hugging Face id, and no
  other value may name a path outside the run's folder (absolute, `~`, or with `..`).
- **A Docker run sees only its own folder** (read-write), the datasets folder (read-only) and the
  model cache. It runs as your user (`--user`), so everything it writes is yours.
- **Files are read and written under the workbench's folders only, never through a link.** Every
  path is checked component by component (`lstat`), links and hard-linked files are refused,
  reads are capped, writes go to a temporary name and are renamed into place. An upload is capped
  at 20 MB.
- **Stop never signals a process the workbench did not start.** It stops the containers and
  process groups it recorded in its own state, or a container carrying the run label; nothing it
  reads from a run folder (which the Agent can write) names a process to kill.
- **The AI assists judge; they do not train.** Each prompt forbids starting a run, names every
  path the Agent may use, and asks for a config file the workbench checks like any other before
  it fills the form. Starting the run stays your click. The Session runs on the model you pick
  (the Project default otherwise).
- **Secrets stay where they are.** Environment values are passed by name, never read out, logged
  or shown; credentials that turn up in a log line are blanked before the page sees it.

## Install

```bash
# from the GitHub Release asset
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.2.0/penguinharness-use-llamafactory-0.2.0.tgz

# or from this checkout
cd plugins/use-llamafactory && npm ci && npm run build
penguin plugin install "$PWD"
```

Then install it on an Agent from the **Plugins** page and open its **LlamaFactory** tab.

The computer needs NVIDIA GPUs and either `llamafactory-cli` or Docker with the NVIDIA runtime;
the environment line on the launch page says what is missing.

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
is skipped. The tests stand in for the computer (`test/fake-machine.ts`: nvidia-smi, Docker, a
detached CLI) and the host (`test/fake-host.ts`: state and Sessions); nothing in them reaches a
real GPU, Docker or model.

## License

Apache-2.0.
