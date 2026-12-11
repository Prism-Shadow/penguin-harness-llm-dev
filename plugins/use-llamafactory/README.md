# @penguinharness/use-llamafactory

[LlamaFactory](https://github.com/hiyouga/LlamaFactory) for PenguinHarness: a training app beside
the chat, and a Skill that lets the Agent drive LlamaFactory itself.

- **The workbench `llamaboard`** (the *LlamaFactory* tab, also on the App Center) is where you
  start runs and follow them:
  - **New run.** The page is a conversation with the Agent: say what you want trained and on
    which data, and **Send** (「发送」; Ctrl+Enter). The Agent brings the data in itself —
    downloads a Hugging Face dataset or a file from a repository, converts a folder of files on
    this computer — writes it into your datasets folder and registers it, and answers in a few
    plain lines with the **checklist** of the run under them: model (a Hugging Face id;
    LlamaFactory downloads it), dataset with its rows, method (LoRA or full, SFT / DPO /
    pre-train), learning rate, length (epochs or steps), LoRA rank with its alpha, batch ×
    accumulation, GPU, run name and the AI's estimated time, each with the Agent's one line of
    why. LoRA is the default (rank 16, alpha 32, dropout 0.05, all linear layers, learning rate
    1e-4). Every row can be changed in place: switching LoRA ↔ full moves the learning rate by ten
    (1e-4 ↔ 1e-5) and a new rank takes alpha to twice it, unless your request or you set that
    value (a diagnosis's fix keeps only what it changed), and a learning rate outside the method's
    usual range (LoRA 5e-5 to 5e-4, full 5e-6 to 5e-5) gets a hint, too low or too high. After
    you switch LoRA ↔ full, the Agent's reasons for the rate and the rank, written for the other
    method, are hidden. The estimated time is the training's; the note under it adds the first
    model download when the model is not in the cache yet. A row you changed
    says so instead of keeping the Agent's reason ("You changed this to 12 steps (AI suggested 10
    steps)", 「你改为 12 步（AI 原建议 10 步）」), also once the run started; a value the launch would refuse says so on its row, and **Advanced** holds the full
    YAML — the rows and the YAML are one config, saved as the run's `config.yaml`. **Confirm and
    start training** (「确认并开始训练」) starts the run and the turn says **Started training
    `<run>`** (「已开始训练 `<run>`」) as a link to its task; **Keep changing** (「继续修改」) goes
    back to the composer. While the Agent works, the steps it takes show as they happen (each
    command's own one-line description), with Stop. A command the Project's command policy asks
    about (`rm -rf` and the like) waits for a person even though the assist runs with every tool
    allowed: the assist then says **Waiting for your approval** (「等待你批准」) with the
    command and **Allow** / **Deny** in place, instead of "Running a command" for good. Follow-ups continue the same conversation in
    the same Session, so the Agent keeps what it found; only the newest checklist can be
    confirmed, each once, and a change after that is a new run. **New conversation** starts over.
  - **Tasks.** Every run under the runs root, newest first — the ones you started here and the
    ones the Agent started from its shell — each on one line with its status (queued, running,
    done, failed, stopped), progress and time left, latest loss and start time, and Stop,
    Retrain and Delete.
  - **A task.** Its curves (training and eval loss, learning rate, gradient norm, smoothed;
    **Compare** adds other runs as removable chips from a searchable list), config, results with
    sample predictions, and log; a run with no points yet opens on its log. A failed run says what
    went wrong in plain words; **Let AI look at it** (「让 AI 看看」) has the Agent read the log and
    the config and answer with the cause in a few plain lines and, when the fix is in the config,
    the fixed run as a checklist under it, confirmed the same way (**Analyze again** asks once
    more).
  - **RSI self-evolution** (「RSI 自进化」) on a finished run that has an eval loss: the Agent tunes
    the learning rate in two serial rounds and nothing else. Round 1 is a hypothesis it reads off
    the baseline's curves (「假设」, e.g. "the eval loss was still falling: 1e-4 is cautious for
    this LoRA run, try 2e-4"); the workbench starts `<stem>-rsi-1` from the baseline's config with only
    `learning_rate` changed, on the baseline's GPUs; round 2 is a decision made from round 1's
    result (「决策」) and starts `<stem>-rsi-2`. The task page shows the trajectory as it happens —
    baseline → round 1 → round 2, each run's learning rate, live progress, best eval loss and its
    change against the baseline, and the Agent's reason — then the best model with the Agent's
    summary, and **Compare the 3 curves** opens the curves with all three. You confirm once, when
    it starts; the rounds start without asking again, and **Stop** ends the RSI and the round
    still training. At most two rounds, one RSI at a time, and every number shown is read from
    the runs' own files.
  - **Retrain** opens the launch page on a turn of its own — 「重新训练 `<run>`」 and the run's
    checklist under a new name (`<run>-2`, …) — with no Agent in it. Runs are never overwritten.
  - **Datasets.** The dataset row opens a small file tree of two folders: LlamaFactory's demo
    data, and **My datasets** (「我的数据集」) — the work folder's datasets folder — each dataset a
    file with its row count and format. Yours usually arrive through the conversation (the Agent
    registers them with the Skill's helper); uploading a `.json` / `.jsonl` file is the secondary
    way in, at the foot of that folder (alpaca, ShareGPT, OpenAI messages, preference pairs or
    plain text — detected, counted, three rows shown, registered in its `dataset_info.json`).
  - **The work folder.** Runs, datasets and the AI's drafts live in one folder — `runs/`,
    `datasets/` and `drafts/` — on the computer the workbench runs on. It is the workbench's own
    data folder until you choose another with the gear in the header (a larger disk, a folder you
    already keep data in); see *The work folder* below.
  - **The environment line**, under the composer, names the GPUs (and which run holds each) and
    what runs start with. When something is missing — no GPU, neither `llamafactory-cli` nor
    Docker, no image that runs on these GPUs — no checklist can be confirmed, the line says what is
    missing, and **Let AI prepare it** (「让 AI 准备环境」) has the Agent pull or build the image.
- **The Skill `use-llamafactory`** teaches the Agent the whole loop from chat: find the runs root
  and the datasets folder, check the machine, bring the data in, write a plain LlamaFactory YAML,
  present the run as a checklist and — once you confirm it — start it through the workbench,
  answering with the link to its task; follow the run, predict, export, serve (from its shell:
  the local CLI, or Docker — including the CUDA 12.8 image for RTX 50xx / Blackwell it ships a
  Dockerfile for), and read failures. Its runs follow the workbench's conventions, so they show up
  in the same task list. Its helper `scripts/lf.mjs` reads the workbench (`paths`, `datasets`,
  `runs`, `run`, `log`, `watch`), runs an RSI's rounds (`rsi status|round|finish <id>`), registers a dataset the Agent put in the datasets folder
  (`register <file> [name]`), starts a run you confirmed (`launch <config.yaml> --name <run>
  [--gpus 0,1]`) and checks the machine (`check`).

![The launch page: the Agent brought the data in and answered with the run's checklist](docs/screenshots/launch-ai-zh.png)

| | |
| --- | --- |
| ![New run](docs/screenshots/launch-empty-en.png) | ![The Agent at work, its steps live](docs/screenshots/conversation-working-zh.png) |
| ![The dataset row as a file tree](docs/screenshots/dataset-tree-zh.png) | ![The work folder](docs/screenshots/settings-en.png) |
| ![Tasks](docs/screenshots/tasks-en.png) | ![Tasks, dark](docs/screenshots/tasks-zh-dark.png) |
| ![A run training, compared with another](docs/screenshots/running-en-dark.png) | ![A failure, read by AI](docs/screenshots/failure-zh.png) |
| ![Retrain: the run's checklist under a new name](docs/screenshots/retrain-en.png) | ![A command waiting for your approval, answered in place](docs/screenshots/approval-zh.png) |
| ![RSI self-evolution: baseline → round 1 → round 2, the best run and the AI's summary](docs/screenshots/rsi-zh.png) | ![Compare the 3 curves](docs/screenshots/rsi-compare-en.png) |

## Ascend NPU (local CLI)

On an Ascend A2/A3 environment, install a matching CANN, PyTorch, torch_npu and
LlamaFactory stack, and put `llamafactory-cli` and `npu-smi` on the PenguinHarness
server's PATH. When NVIDIA devices are absent, the workbench uses `npu-smi info`
and `npu-smi info -m` to list healthy, mapped NPUs. The existing `--gpus` flag
selects logical device IDs, not physical card IDs; an existing
`ASCEND_RT_VISIBLE_DEVICES` mask is respected. NPU runs use the local CLI with
`ASCEND_RT_VISIBLE_DEVICES`, without NVIDIA CUDA allocator settings.

NVIDIA detection and Docker launches are unchanged. Ascend Docker launches are
not supported by this change. A single visible NPU also accepts its actual physical
card ID as an alias; arbitrary or ambiguous IDs are rejected. Device detection does not validate the underlying
driver or guarantee that PyTorch can initialize it; test the vendor runtime
separately. Router-lab's standalone B6 evaluation also has a local Ascend route, using the
same logical device selection and a runtime probe.

## The work folder

Everything the workbench keeps is in one folder on its computer:

```
<work folder>/runs/<run>/     one run each: its output_dir
<work folder>/datasets/       your datasets and their dataset_info.json
<work folder>/drafts/         the configs the AI drafts, shown as checklists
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
running and no AI assist is working, since those name the folder they began in. An assist whose
Session ended while no page watched it is settled whenever the settings are read; the ones still
working are listed there, each with **Stop**, and deleting a run ends the assists working on it.
A run's RSI and its diagnosis show only on that run in the folder they began in: never on another
folder's run of the same name, nor on a run made again under the name. Diagnoses saved by 0.3.0
recorded no folder and no longer show; pressing **Let AI look at it** again diagnoses the run anew.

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

The workbench starts a run itself, and only on your confirm: **Confirm and start training** on a
checklist (`POST /assists/<id>/confirm`, or `POST /runs` for Retrain), or a run you confirmed in
chat that the Agent passes on with `lf.mjs launch` (`POST /runs`). Each checks the config the same
way and answers with the link to the run's task; the Agent is told never to train while the
workbench asks it, and a checklist starts one run at most. It runs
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
  `ALL_PROXY` is not passed on: it is usually a SOCKS proxy, which the image's `httpx` cannot use
  without `socksio`, and the download then fails; `HTTPS_PROXY` / `HTTP_PROXY` are.
- **GPU memory.** Every run trains with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (a
  value in the server's environment wins), as router-lab's own script does, so torch reuses the
  memory it frees: a short LoRA run of Qwen3.5-0.8B (rank 16, batch 2, cutoff 2048) peaked at
  14.6 GB with it and 29.5 GB without. The full run (3 epochs) peaks at 16.7 GB on its longest
  batches, whatever the eval batch; batch 1 with accumulation 16 peaks at 9.7 GB, with the same
  eval loss, and trains in about twice the time.

## Safety

The workbench starts programs on your computer when you confirm a run, and the AI assists run the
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
  run (the one exception is an RSI you started, whose two rounds the workbench itself starts from
  the baseline's config with only the learning rate changed, refusing anything else), forbids
  destructive commands (`rm -rf`, `docker rm`, `sudo`: the assist names them in its answer
  instead), keeps a configure turn on its request, names every path the Agent may use (the datasets folder for data it brings in), and asks
  for a config file the workbench checks like any other before it shows it as a checklist. A dataset the
  Agent registers is read from the datasets folder only — a file name, no path, no link — and
  its entry is written by the handler from the rows it reads. Starting the run stays your click
  on the checklist, and one checklist starts one run at most. The Session runs on the model you pick
  (the Project default otherwise).
- **Secrets stay where they are.** Environment values are passed by name, never read out, logged
  or shown; credentials that turn up in a log line are blanked before the page sees it.

## Install

```bash
# from the GitHub Release asset
penguin plugin install https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz

# or from this checkout
cd plugins/use-llamafactory && npm ci && npm run build
penguin plugin install "$PWD"
```

Then install it on an Agent from the **Plugins** page and open its **LlamaFactory** tab.

**On a GPU server connected through Machines**, the plugin goes into that machine's plugin library.
Download the `.tgz` on your own computer. On the **Plugins** page, open **···** → **Show plugins
from** (「显示插件来自」) and pick the machine, then **Import plugin** (「导入插件」) → **File**
(「文件」) and choose the `.tgz`. The dialog's heading names the destination, **Plugin library on
`<machine>`** (「`<machine>` 的插件库」): the file goes through the machine's connection, and the
machine unpacks and keeps the package, so the server needs no access to GitHub. With **All
machines** or this server picked, Import plugin installs into the library of the server you are
on instead. Then click **Install** on the plugin's card and set **Install to** to an Agent on that
machine. Two other ways reach the same library: open a new chat with the Agent that runs there,
attach the file (the composer's **+** → attach a file) and ask it to install the plugin into the
machine's plugin library and on itself; or, from a terminal on the server, run
`penguin plugin install ./penguinharness-use-llamafactory-0.5.0.tgz`, then `penguin agent plugin
add use-llamafactory --agent-id <id>`. A server PenguinHarness installed through Machines has its
own Node and no `node` on PATH; the Skill tells the Agent to use that one. Behind a network that
does not reach GitHub, send the file rather than a link, and put `HF_ENDPOINT` (a Hugging Face
mirror) in the server's `~/.env` so runs download the model from it.

For NVIDIA GPUs, install either `llamafactory-cli` or Docker with the NVIDIA runtime.
For Ascend, use the local CLI setup described above. The environment line on the launch page
shows which runner is available.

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
