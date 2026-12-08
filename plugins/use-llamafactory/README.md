# @penguinharness/use-llamafactory

[LlamaFactory](https://github.com/hiyouga/LlamaFactory) for PenguinHarness: a training app beside
the chat, and a Skill that lets the Agent drive LlamaFactory itself.

- **The workbench `llamaboard`** (the *LlamaFactory* tab, also on the App Center) is where you
  start runs and follow them:
  - **New run.** A conversation with the Agent is the page: say what you want trained and on
    which data, and press **Configure with AI** (「AI 帮我配置」). The Agent brings the data in
    itself — downloads a Hugging Face dataset or a file from a repository, converts a folder of
    files on this computer — writes it into your datasets folder and registers it, then fills the
    plan and says in a few plain lines what it did and why; the fields it changed carry a mark
    until you edit them. While it works, the steps it takes show as they happen (each command's
    own one-line description), with Stop. Follow-ups (**Send**, 「发送」) continue the same
    conversation in the same Session, so the Agent keeps what it found; **New conversation**
    starts over. Ctrl+Enter sends. The plan is six cards — model (a Hugging Face id; LlamaFactory downloads
    it), dataset with its rows, method (LoRA or full, SFT / DPO / pre-train), length (epochs or
    steps), GPU and run name — each opening its own small editor in place. **Start training** sits
    right under the plan and stays in view, with the reason beside it when it is off. **More
    settings** (「更多参数」) holds the rest — the template (it follows the model: Qwen3.5 →
    `qwen3_5` with `enable_thinking: false`), learning rate, LoRA rank, cutoff, batch and
    accumulation, the eval split — and the YAML itself: the plan, the settings and the YAML are one
    config, and the YAML is what is saved as the run's `config.yaml`.
  - **Tasks.** Every run under the runs root, newest first — the ones you started here and the
    ones the Agent started from its shell — each on one line with its status (queued, running,
    done, failed, stopped), progress and time left, latest loss and start time, and Stop,
    Retrain and Delete.
  - **A task.** Its curves (training and eval loss, learning rate, gradient norm, smoothed;
    **Compare** adds other runs as removable chips from a searchable list), config, results with
    sample predictions, and log; a run with no points yet opens on its log. A failed run says what
    went wrong in plain words; **Let AI look at it** (「让 AI 看看」) has the Agent read the log and
    the config and answer with the cause in a few plain lines and a fixed config you take into
    Retrain with one click (**Analyze again** asks once more).
  - **Retrain** opens the form with the run's config under a new name (`<run>-2`, …). Runs are
    never overwritten.
  - **Datasets.** The dataset card opens a small file tree of two folders: LlamaFactory's demo
    data, and **My datasets** (「我的数据集」) — the work folder's datasets folder — each dataset a
    file with its row count and format. Yours usually arrive through the conversation (the Agent
    registers them with the Skill's helper); uploading a `.json` / `.jsonl` file is the secondary
    way in, at the foot of that folder (alpaca, ShareGPT, OpenAI messages, preference pairs or
    plain text — detected, counted, three rows shown, registered in its `dataset_info.json`).
  - **The work folder.** Runs, datasets and the AI's drafts live in one folder — `runs/`,
    `datasets/` and `drafts/` — on the computer the workbench runs on. It is the workbench's own
    data folder until you choose another with the gear in the header (a larger disk, a folder you
    already keep data in); see *The work folder* below.
  - **The environment line** names the GPUs (and which run holds each) and what runs start with.
    When something is missing — no GPU, neither `llamafactory-cli` nor Docker, no image that
    runs on these GPUs — Start is off, the line says what is missing, and **Let AI prepare it**
    (「让 AI 准备环境」) has the Agent pull or build the image.
- **The Skill `use-llamafactory`** teaches the Agent the whole loop from chat: find the runs root
  and the datasets folder, check the machine, write a plain LlamaFactory YAML, launch in the
  background (the local CLI, or Docker — including the CUDA 12.8 image for RTX 50xx / Blackwell
  it ships a Dockerfile for), follow the run, predict, export, serve, and read failures. Its
  runs follow the workbench's conventions, so they show up in the same task list. Its helper
  `scripts/lf.mjs` reads the workbench (`paths`, `datasets`, `runs`, `run`, `log`, `watch`),
  registers a dataset the Agent put in the datasets folder (`register <file> [name]`), and checks
  the machine (`check`).

![The launch page after 「AI 帮我配置」: the Agent brought the data in and filled the plan](docs/screenshots/launch-ai-zh.png)

| | |
| --- | --- |
| ![New run](docs/screenshots/launch-empty-en.png) | ![The Agent at work, its steps live](docs/screenshots/conversation-working-en.png) |
| ![The dataset card as a file tree](docs/screenshots/dataset-tree-zh.png) | ![The work folder](docs/screenshots/settings-en.png) |
| ![Tasks](docs/screenshots/tasks-en.png) | ![Tasks, dark](docs/screenshots/tasks-zh-dark.png) |
| ![A run training, compared with another](docs/screenshots/running-en-dark.png) | ![A failure, read by AI](docs/screenshots/failure-zh.png) |
| ![Retrain](docs/screenshots/retrain-en.png) | |

## The work folder

Everything the workbench keeps is in one folder on its computer:

```
<work folder>/runs/<run>/     one run each: its output_dir
<work folder>/datasets/       your datasets and their dataset_info.json
<work folder>/drafts/         the configs the AI writes for the launch form
```

By default that is the workbench's own data folder — exactly where 0.2 kept these three folders,
so an upgrade moves nothing. The gear in the header opens the settings, where you type another
folder; the handler checks it on the workbench's own computer as you type:

- an absolute path (a leading `~` is your home folder), with no `.` or `..` segment;
- no link anywhere along it (every component is `lstat`ed; a link refuses the path and names
  the real folder to use instead);
- a folder, or nothing yet — it is created, with its three folders;
- never the filesystem root or a system folder, and never inside the workbench's own runs,
  datasets or drafts folder;
- inside your home folder or the default folder — anywhere else you confirm it first.

The choice is kept in the workbench's state. It can change only while no run is queued or
running and no AI assist is working, since those name the folder they began in.

**Runs in the folder left behind stay where they are.** Nothing is moved or copied. The task
list shows the runs of the folder in effect; the settings list the folders used before, each
with its run count, and switching back to one shows its runs again — the ones the workbench
started keep their history (who started them, on which GPUs). A run's container and log always
use the folder the run started in. If the chosen folder disappears (removed, or replaced by a
link), the workbench falls back to the default folder and says so on the page.

A state file written by 0.2 needs nothing: it has no chosen folder, so the default is in effect,
and its runs are that folder's.

**Uninstalling the plugin removes the workbench's own data folder** — the default work folder,
with its runs and datasets (PenguinHarness deletes an Agent's app data with the plugin). A work
folder you chose is not touched, so keep runs you care about there.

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
- **Files are read and written under the work folder only, never through a link.** Every
  path is checked component by component (`lstat`), links and hard-linked files are refused,
  reads are capped, writes go to a temporary name and are renamed into place. An upload is capped
  at 20 MB.
- **Stop never signals a process the workbench did not start.** It stops the containers and
  process groups it recorded in its own state, or a container carrying the run label; nothing it
  reads from a run folder (which the Agent can write) names a process to kill.
- **The AI assists judge and bring data in; they do not train.** Each prompt forbids starting a
  run, names every path the Agent may use (the datasets folder for data it brings in), and asks
  for a config file the workbench checks like any other before it fills the form. A dataset the
  Agent registers is read from the datasets folder only — a file name, no path, no link — and
  its entry is written by the handler from the rows it reads. Starting the run stays your click. The Session runs on the model you pick
  (the Project default otherwise).
- **Secrets stay where they are.** Environment values are passed by name, never read out, logged
  or shown; credentials that turn up in a log line are blanked before the page sees it.

## Install

```bash
# from the GitHub Release asset
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.3.0/penguinharness-use-llamafactory-0.3.0.tgz

# or from this checkout
cd plugins/use-llamafactory && npm ci && npm run build
penguin plugin install "$PWD"
```

Then install it on an Agent from the **Plugins** page and open its **LlamaFactory** tab.

**On a GPU server connected through Machines**, install it with the Agent that runs there: download
the `.tgz` on your own computer, open a new chat with that Agent, attach the file (the composer's
**+** → attach a file) and ask it to install the plugin into the machine's plugin library and on
itself. The Plugins page's **Import plugin** installs on the computer you are on, even while it shows
a machine. From a terminal on the server, `tar -xzf penguinharness-use-llamafactory-0.3.0.tgz &&
penguin plugin install ./package` puts it in that machine's library (a bare `.tgz` path is refused),
and an Agent created there afterwards can pick it under Plugins. A server PenguinHarness installed
through Machines has its own Node and no `node` on PATH; the Skill tells the Agent to use that one. Behind a network that
does not reach GitHub, attach the file rather than pasting a link, and put `HF_ENDPOINT` (a Hugging
Face mirror) in the server's `~/.env` so runs download the model from it.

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
