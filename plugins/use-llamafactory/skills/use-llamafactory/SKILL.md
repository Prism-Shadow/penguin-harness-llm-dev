---
name: use-llamafactory
description: Fine-tune, evaluate, export and serve language models with LlamaFactory (llamafactory-cli) yourself — write the YAML, launch the run in the background on a GPU or Ascend NPU through the local CLI, or an NVIDIA GPU through Docker (RTX 50xx / Blackwell included), follow it, and read its failures — beside the LlamaFactory workbench, where the user starts runs too and follows every run with its curves. Use whenever the user asks to fine-tune, SFT, LoRA, QLoRA, DPO or otherwise train a model with LlamaFactory, to predict or evaluate with a trained model, to merge a LoRA adapter, to serve a model, or to see training curves.
version: 2026.12.10.1
---

# LlamaFactory

You run LlamaFactory for the user with a YAML you write. A training run starts through the **LlamaFactory workbench** (the *LlamaFactory* tab beside the chat, workbench id `llamaboard`) once the user has confirmed its checklist (section 5); prediction, export and serving you run yourself from your shell (`llamafactory-cli train | export | api`, section 6). The workbench is a training app beside you: the user also tells you there what to train and on which data, you bring the data in and draft the run, and the user checks it as a checklist and confirms to start it; every run — yours included — shows in its task list with its curves, config, results and log. Both of you work in the same work folder, with the same conventions (section 6, *Sharing the runs root with the workbench*), so every run shows up in one list whoever started it.

Use the helper that ships with this Skill for everything that touches the workbench and for the machine check:

```bash
LF="node <this skill directory>/scripts/lf.mjs"
$LF paths            # {"workDir", "runsRoot", "datasetsDir", "draftsDir"} — where runs and datasets go
$LF datasets         # the datasets a run can use, with their files, formats and row counts
$LF register <file> [name]
                     # registers a .json / .jsonl file you put in datasetsDir (section 3)
$LF launch <config.yaml> --name <run> [--gpus 0,1]
                     # starts a run the user confirmed, through the workbench (section 5)
$LF check            # llamafactory-cli, Docker and its LlamaFactory images, the GPUs
$LF runs             # every run, the workbench's and yours: status, step, loss, best eval loss
$LF watch <run> 60   # follow one run until it ends (60 minutes at most)
$LF log <run> 80     # the end of its running_log.txt
$LF rsi status <assist>
                     # an RSI the user started in the workbench: baseline, rounds, eval losses (section 6)
```

If `node` is not on PATH — a GPU server PenguinHarness installed through Machines carries its own Node at `~/.penguin/node/bin/node` and does not put it on PATH — use that Node instead: `LF="$HOME/.penguin/node/bin/node <this skill directory>/scripts/lf.mjs"`.

## 1. Where runs go

Run `$LF paths` and use the `runsRoot` it prints, exactly; never work a path out from the Environment block, guess one, or reuse one from an earlier conversation. Everything the workbench keeps is in one **work folder** (`workDir`): `runs/`, `datasets/` and `drafts/`. It is the workbench's own data folder unless the user chose another in the workbench's settings (the gear in its header) — a larger disk, say — and it can change between conversations, so ask `$LF paths` each time. A **run** is one folder `<runsRoot>/<run>/`, and that folder is the run's LlamaFactory `output_dir`. The workbench lists every folder under the runs root as a run.

- Name a run with letters, digits, `.`, `_` and `-` only (at most 128 characters), saying what it is: `qwen3.5-0.8b-lora-alpaca`. A new attempt gets a new name (`…-2`) rather than reusing a folder, so both stay comparable on the Curves tab.
- Only runs go in the runs root: no datasets, no code, no downloaded models.
- A run the workbench started is the workbench's: never write into its folder, and stop it only when the user asks (its Stop button, or `docker stop` of its container).

## 2. Check the machine

Run `$LF check`. It prints whether `llamafactory-cli` is on PATH, the Docker server version, the local LlamaFactory images with the torch and CUDA versions inside each, and every GPU with its compute capability and memory. Then choose how to run:

| What `check` shows | How to run LlamaFactory |
| --- | --- |
| Devices with `backend: "npu"` | Local CLI only, with matching CANN, PyTorch and torch_npu; use the logical device indexes printed by `check` |
| `llamafactoryCli` is set | the local CLI (section 6, *Local*) |
| Docker, GPUs below compute capability 12 | Docker with the official image `hiyouga/llamafactory:latest` |
| Docker, any GPU at compute capability 12.x (`needsCu128Image: true`: RTX 50xx, Blackwell) | Docker with an image built from this Skill's `reference/docker/Dockerfile` (torch for CUDA 12.8) |
| no GPU or NPU | stop and tell the user: training on CPU is not practical |

The official image cannot run on compute capability 12.x: its torch is built for CUDA 12.4 and stops at sm_90. Before building, see whether a local image already works there — `check` marks an image `runsOnComputeCapability12: true` when its torch is built for CUDA 12.8 or newer. Use such an image (for Qwen3.5, not one with torch 2.9). Otherwise build one (a few minutes, about 13 GB), and tell the user you are doing it:

```bash
docker build -t llamafactory:cu128 "<this skill directory>/reference/docker"
```

For Ascend, do not build or select a CUDA Docker image. If the local CLI is missing or the runtime fails, ask the user to install or repair the supported Ascend environment. The presence of a device in `check` is not proof that the driver can execute a tensor operation. Use the logical device index (not the physical card ID); the helper retains `--gpus` for both backends. Do not silently select a different device from the one requested.

Pick a GPU whose `memoryUsedMiB` is small, and use one GPU unless the user asks for more or the model does not fit on one. The workbench may be training on a GPU, or holding it for a queued run: `$LF runs` lists those, and its environment line names which run uses each GPU.

## 3. Data

The user's datasets live in the work folder's **datasets folder** (`datasetsDir` from `$LF paths`), registered in `datasetsDir/dataset_info.json` — LlamaFactory's registry, which reads a dataset by its name there. Those are the datasets the workbench's dataset picker shows under 「我的数据集」 (My datasets). When the user asks for data that is not there yet — a Hugging Face dataset, a file at a URL or on this machine, data you generate or convert — bring it in yourself rather than asking them to upload it:

1. Write it as **one .json (a JSON list) or .jsonl file directly in `datasetsDir`** — a file name, no subfolder, no link — in one of the formats below. Convert other shapes (CSV, parquet, a different column layout) with a short script; keep the rows otherwise as they are.
2. **Register it**: `$LF register <file name> [dataset name]`. The workbench reads the file's first rows, tells its format, counts the rows and writes the entry with the columns that format needs (keeping the entries already there). The dataset name defaults to the file name without its extension; letters, digits, `.`, `_` and `-` only. It refuses a name another file holds, a file outside the folder or a link, and rows of no format below — and says which.
3. Check with `$LF datasets`: the dataset is listed with its rows and format, and the user sees it in the picker.

If the helper cannot reach the workbench (no workbench on this Agent), add the entry to `dataset_info.json` yourself: `{"<name>": {"file_name": "<file>", …}}` with the `formatting` and `columns` below. A file left unregistered still shows in the picker and is registered when a run first uses it. Files larger than the picker's upload limit (20 MB) only come in this way.

The formats the workbench detects, and the entry `register` writes for each:

| Rows | Format | Entry |
| --- | --- | --- |
| `{"instruction", "input", "output"}` (plus optional `system`, `history`) | alpaca | `"columns": {"prompt": "instruction", "query": "input", "response": "output"}` |
| `{"conversations": [{"from": "human", "value": …}, {"from": "gpt", "value": …}]}` | ShareGPT | `"formatting": "sharegpt", "columns": {"messages": "conversations"}` |
| `{"messages": [{"role": "user", "content": …}, {"role": "assistant", "content": …}]}` | OpenAI messages | `"formatting": "sharegpt"`, `"columns": {"messages": "messages"}` and the role `tags` |
| `{"instruction", "input", "chosen", "rejected"}` | preference pairs (DPO) | `"ranking": true` with `chosen` and `rejected` columns |
| `{"text"}` | plain text (pre-training) | `"columns": {"prompt": "text"}` |

`reference/examples/dataset_info.json` has an entry of each kind. KTO data instead marks each answer good or bad in a boolean column mapped as `kto_tag` (write that entry yourself). A Hugging Face dataset can also be registered without a file, as `"hf_hub_url": "<org>/<name>"`, but a file in the folder is what the picker counts and previews. Read a few rows of the data before training and check that the columns exist.

Example: the Router Lab data (a difficulty label per question, alpaca format) is in the repository `github.com/Prism-Shadow/penguin-harness-llm-dev` under `router-lab/data/llamafactory/`: `router_train.json` (800 rows), `router_val.json` (200), `router_test.json` (300). To bring it in, download those files into `datasetsDir` (or clone the repository elsewhere and copy them) and register each.

In a config the workbench writes, `dataset_dir: <datasets>` means the datasets folder and `<builtin>` LlamaFactory's own demo data. LlamaFactory's demo datasets (`alpaca_en_demo`, `alpaca_zh_demo`, `identity`, `dpo_en_demo`, …) are in its `data/` folder, which is `/app/data` inside the Docker images: `dataset_dir: /app/data` uses them with nothing to mount. Never put datasets in the runs root.

## 4. Write the YAML

For a run the workbench starts (section 5), write the YAML in the drafts folder, **`<draftsDir>/<run>.yaml`**: the workbench makes the run's folder itself and refuses a name whose folder exists. For a run you launch from the shell (section 6), make the run's folder and write its YAML **as `<runsRoot>/<run>/config.yaml`** — the workbench shows that file as the run's Config. Start from `reference/examples/sft_lora.yaml` (LoRA SFT of `Qwen/Qwen3.5-0.8B`) or from a YAML the user or a repository supplies, and keep it plain LlamaFactory:

- `output_dir: <runsRoot>/<run>` — absolute, exactly the run's folder; leave it out of a draft, which the workbench gives its run's folder. With a YAML from elsewhere, copy it to `config.yaml` and change only `output_dir` (and paths that must be absolute).
- `model_name_or_path:` a Hugging Face model id such as `Qwen/Qwen3.5-0.8B`. LlamaFactory downloads the model itself on first use into the Hugging Face cache (`HF_HOME`, by default `~/.cache/huggingface`). Do not download models yourself or point at a local copy unless the user gives you one. For a mirror, set LlamaFactory's own environment variables when you launch: `HF_ENDPOINT=<mirror URL>`, or `USE_MODELSCOPE_HUB=1` with the model's ModelScope id.
- **Method.** LoRA unless the user asks for a full fine-tune: `finetuning_type: lora`, `lora_rank: 16`, `lora_alpha: 32` (2 × rank), `lora_dropout: 0.05`, `lora_target: all`, and `learning_rate: 1.0e-4` — LoRA learns at about ten times a full fine-tune's rate, so a full fine-tune (`finetuning_type: full`, no `lora_*` keys) starts around `1.0e-5`. Write rates as `1.0e-4`, never `1e-4`, which YAML reads as a string. Qwen3.5 loads without `trust_remote_code`.
- `template:` the model family's template — the same one in training, prediction, export and serving. For Qwen3.5 it is `qwen3_5` with `enable_thinking: false` for data without a thinking part (or `qwen3_5_nothink`).
- `logging_steps:` small enough for a curve (1 for short runs, up to about 1% of the steps for long ones), `plot_loss: true`, `report_to: none`.
- An eval loss curve needs `val_size` (or `eval_dataset`) with `eval_strategy: steps` and `eval_steps`.
- Never put a token or key in the YAML; a gated model reads `HF_TOKEN` from the environment.

## 5. Starting a run for the user

When the user asks you in chat to train something, the run starts through the workbench, and only once the user has confirmed it:

1. **Draft it.** Bring in the data (section 3) and write the config as flat `key: value` LlamaFactory YAML in the drafts folder (section 4). `dataset_dir` is `datasetsDir` (or `<datasets>`) for the user's data, `/app/data` (or `<builtin>`) for the Docker image's demos.
2. **Present the checklist**: the model, the dataset with its rows, the method (LoRA or full; SFT, DPO or pre-training), the learning rate, the length (epochs or max steps), the LoRA rank and alpha (LoRA only), batch size × gradient accumulation, the GPU, the run name and about how long it will take — each with one short line of why. If the chat shows A2UI blocks (the a2ui plugin is installed), make it an A2UI form so the user can change a value in place: a form holds at most six fields, so give it the values the user is most likely to change (length, learning rate, GPU, run name, …) and list the rest above it. Otherwise write it as a plain list. Then ask the user to confirm it or to say what to change.
3. **Never start a run without that confirmation.** When the user changes something, present the changed checklist and ask again.
4. **On confirmation, start it**: `$LF launch <draftsDir>/<run>.yaml --name <run> --gpus 0`. The workbench checks the config exactly as its own launch page does, writes it into the run's folder and starts it — or queues it while its GPU is busy. Without `--gpus` it takes the first free GPU.
5. **Answer with the task link** it prints (`Started <run>: /app/…`), as a Markdown link — `[<run>](/app/…)` — that opens the run's task, with its curves and log, in the LlamaFactory tab.
6. **When the workbench refuses it**, `launch` prints `Not started:` and one line per problem, and exits 1; nothing started. Fix what it names — a taken name gets a new one (`<run>-2`), an unregistered dataset is registered first (section 3), a GPU that is not there is another from `$LF check` — present the changed checklist, and launch only after the user confirms again. Exit code 2 is a usage error: no `--name`, or a file it cannot read.

Keep the shell route of section 6 for what the workbench does not start — prediction, evaluation, export and serving (section 8), a config the workbench refuses that LlamaFactory takes — or for when the user asks for it. The same rule holds there: nothing trains before the user confirms.

## 6. Launch from the shell (advanced)

Every launch sends LlamaFactory's output to `running_log.txt` in the run's folder and ends with an exit marker line, which the workbench reads for the Log tab and for the run's status:

```bash
RUN="<runsRoot>/<run>"
```

*Local:*

```bash
cd "$RUN" && CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup sh -c \
  'llamafactory-cli train config.yaml > running_log.txt 2>&1; echo "llamafactory-cli exited with status $?" >> running_log.txt' \
  > /dev/null 2>&1 &
```

*Local Ascend NPU* — use the same detached command above, replacing the two CUDA-specific assignments with `ASCEND_RT_VISIBLE_DEVICES=0` (or the logical ID chosen by the user). Use the local CLI for prediction, export and serving too. Do not set CUDA allocator variables for NPU runs.

*Docker (NVIDIA only)* — the runs root (a prediction reads another run's adapter) and the dataset folder are mounted at the same paths inside the container, so every path in the YAML is the same inside and out, and the label names the run's folder so the workbench can tell the run is alive and stop it:

```bash
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$HF_CACHE"
docker run -d --rm --init --name "lf-<run>" --label "penguin.llamafactory.run=$RUN" --gpus device=0 --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=lf -e LOGNAME=lf -e MPLCONFIGDIR=/tmp \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e HF_HOME=/hf -v "$HF_CACHE:/hf" \
  -v "<runsRoot>:<runsRoot>" -v "<dataset_dir>:<dataset_dir>:ro" -w "$RUN" \
  <image> sh -c 'llamafactory-cli train config.yaml > running_log.txt 2>&1; echo "llamafactory-cli exited with status $?" >> running_log.txt'
```

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (both ways) lets torch reuse freed GPU memory: a LoRA run of Qwen3.5-0.8B (rank 16, batch 2, cutoff 2048) trains at about 15 GB with it and about 30 GB without, and peaks at about 17 GB on its longest batches; batch 1 with accumulation 16 peaks at about 10 GB and takes about twice as long.
- `--user` keeps the outputs yours; `USER` and `LOGNAME` must be set with it, or torch fails with `getpwuid(): uid not found`. Make the cache folder before the first run, or Docker creates it owned by root.
- Pass `-e HF_ENDPOINT=…`, `-e USE_MODELSCOPE_HUB=1` or `-e HF_TOKEN` when you use them. A download proxy on the host's loopback is reachable from the container only with `--network host` (then `-e HTTPS_PROXY=…`).
- Leave out the dataset mount when the data is the image's own `/app/data`.
- `--gpus device=N` picks host GPU N (`--gpus '"device=0,1"'` for two); `docker stop lf-<run>` stops the run. `--init` lets it stop at once. With the label the workbench sees the container: the run reads `running` while it lives, and the user can stop it from the task list. A run without the label (or a local one) is `running` while it writes and `stopped` after 10 quiet minutes.

Then tell the user the run's name and that it is in the **LlamaFactory** tab's task list, where its curves open with it.

### Sharing the runs root with the workbench

The user starts runs from the workbench too, and its runs follow the same conventions as yours, so either of you can read the other's:

- **One runs root.** Every run is a folder under `runsRoot`, its `output_dir`, never reused: a new attempt gets a new name. The workbench's Retrain does the same (`<run>-2`, …).
- **`config.yaml`** in the folder is the config the run started with. The workbench writes it for its runs; you write it for yours. Its Retrain starts from it, so keep it plain flat `key: value` LlamaFactory YAML when you can — the workbench's checklist edits only that.
- **`running_log.txt` and the exit marker.** Every launch sends LlamaFactory's output there and appends `llamafactory-cli exited with status N`. A run the workbench stops gets `llamafactory-cli was stopped from the LlamaFactory workbench`.
- **`launch.json`** in a workbench run's folder says how it started (runner, GPUs, image, container); it is information, not a control.
- **Containers.** The workbench's are named `lf-<run>-<6 hex>`; yours `lf-<run>`. Both carry the `penguin.llamafactory.run` label.
- **GPUs.** The workbench queues a run whose GPUs are busy — with its own runs or any other process — and starts it when they free. Check `$LF runs` and `$LF check` before you take a GPU, so you do not start on one a queued run is waiting for without telling the user.
- **When the workbench asks you** (a message on its launch page, 「让 AI 看看」 or 「让 AI 准备环境」 starts a turn with you), its message says exactly what to write and where — a config and a few lines about it in its drafts folder, or a ready machine. The launch page is a conversation: the user's follow-ups arrive as further messages in the same Session, each naming its own draft files and the runs the user already started from it. Bring in any data the request needs (section 3), do what the message asks, and do not start training — not even with `$LF launch`: the workbench shows your draft as a checklist, and the run starts when the user presses its 「确认并开始训练」 (Confirm and start training) button.
- **When the workbench runs an RSI** (the user pressed 「RSI 自进化」, *RSI self-evolution*, on a finished run), its message names the RSI's assist id and the baseline's curves. That is the one case where runs start without a checklist: the user's press is the consent for at most two rounds that change only the learning rate, and the workbench starts each one itself when you ask — `$LF rsi round <assist> --lr <rate> --why "<reason>"` (it copies the baseline's config and sets `learning_rate`; it refuses a third round, a second round while the first still trains, a learning rate already tried, and anything after the user pressed Stop). Wait for each with `$LF watch <run> 30`, read the results with `$LF rsi status <assist>`, decide the next learning rate from them, and end with `$LF rsi finish <assist> --best <run> --summary "<text>"`. Never start an RSI's runs any other way.
- **Never run destructive commands for the workbench** — no `rm -rf`, no deleting files you did not write, no `docker rm`/`rmi`, no `sudo`. A command the Project's policy asks about waits for the user's approval even in the workbench's allow-all Sessions; the workbench page shows it, but say in your summary what should be removed instead of removing it.

## 7. Follow it

```bash
$LF watch <run> 60
```

prints a line whenever the run moves (status, step, loss, best eval loss, time left) and exits 0 when it is done, 1 when it failed or stopped (printing the end of its log), 3 when it is still running after the time you gave — run it again to keep waiting — and 4 when the workbench could not be read for several polls in a row (the run may still be going: run it again). Do not loop on `sleep` yourself. A run is:

| status | meaning |
| --- | --- |
| `queued` | started from the workbench, waiting for its GPUs |
| `running` | its container or process is alive; for a run the workbench cannot see, no results yet and something written in the last 10 minutes (downloading and preprocessing count) |
| `done` | LlamaFactory saved its results, or exited with status 0 |
| `failed` | the log ends in an error, or LlamaFactory exited with another status; `statusDetail` is the error line |
| `stopped` | stopped from the workbench, or no results, no error and the process went away (killed, out of host memory, a container removed) |

## 8. Predict, evaluate, export, serve

Each of these is a run of its own: a new folder under the runs root with its YAML saved as `config.yaml` in it, launched from the shell as in section 6 — with `llamafactory-cli train` for prediction and evaluation, and with `export` or `api` in place of `train` for the other two:

- **Predict** with a LoRA run: `stage: sft`, `do_predict: true`, `predict_with_generate: true`, `model_name_or_path:` the base model, `adapter_name_or_path: <runsRoot>/<train run>`, `finetuning_type: lora`, the same `template`, `eval_dataset:` the data to predict, `max_new_tokens`, `output_dir: <runsRoot>/<train run>-predict`. It writes `generated_predictions.jsonl` (`{"prompt", "predict", "label"}` per line, in the dataset's order and without ids: line *i* is row *i*) and `predict_results.json`; the Results tab shows both.
- **Evaluate** the loss on held-out data: `do_eval: true` with `eval_dataset`; it writes `eval_results.json`.
- **Export** (merge a LoRA into the base): `llamafactory-cli export config.yaml` in `<runsRoot>/<train run>-merged/`, with `model_name_or_path`, `adapter_name_or_path`, `template`, `finetuning_type: lora` and `export_dir: <runsRoot>/<train run>-merged` (the merged model lands beside its config and log).
- **Serve**: `API_HOST=127.0.0.1 API_PORT=8000 llamafactory-cli api config.yaml` in `<runsRoot>/<train run>-api/`, with `model_name_or_path` (and the adapter) and `template`, answers OpenAI-style `POST /v1/chat/completions`. It listens on every interface without `API_HOST` and has no key, so keep it on loopback unless the user asks otherwise; in Docker run it as `lf-api-<run>` with `-p 127.0.0.1:<port>:8000 -e API_PORT=8000`. The first request after it starts is slow (kernels compile); `GET /v1/models` answers once it is ready. A server writes nothing while idle, so its run reads `stopped` after 10 quiet minutes even while it serves: `docker ps` or `GET /v1/models` tells.

## 9. Read failures

When `watch` reports `failed`, read the error line and the end of the log (`$LF log <run> 120`), fix the cause, and start a new run under a new name:

| In the log | Fix |
| --- | --- |
| `CUDA out of memory`, `torch.OutOfMemoryError` | a LoRA run: lower `lora_rank`, set `per_device_train_batch_size: 1` and raise `gradient_accumulation_steps` to keep the effective batch, lower `cutoff_len`, then `quantization_bit: 4` (QLoRA); a full fine-tune: the same batch and cutoff changes, or LoRA instead; either: a GPU with free memory |
| `no kernel image is available for execution on the device` | the image's torch predates the GPU: the cu128 image (section 2) |
| `Unsupported torch version` … `Conv3D` | torch 2.9 with Qwen3.5: an image with torch 2.10 (the cu128 image) |
| `KeyError: 'getpwuid(): uid not found'` | add `-e USER=lf -e LOGNAME=lf` to `docker run` |
| `Template … does not exist`, or training targets or outputs in the wrong format | the template of the model family, the same in every stage; for Qwen3.5 `qwen3_5` with `enable_thinking: false` |
| `Undefined dataset … in dataset_info.json`, `File … not found`, a `KeyError` on a column | the entry's name, `file_name` relative to `dataset_dir`, `formatting` and `columns` (section 3) |
| `Cannot find valid samples` | the columns or the formatting do not match the data, or `cutoff_len` is too short for it |
| cannot connect to the Hugging Face Hub, timeouts while downloading | a mirror through `HF_ENDPOINT`, `USE_MODELSCOPE_HUB=1`, or a proxy |
| `Output directory … already exists and is not empty` | a new run name |
| `stopped`, no error in the log | the process was killed (often host memory): fewer `preprocessing_num_workers` and `dataloader_num_workers`, or a smaller batch |

If the cause is none of these, stop and report the run's name, the error line and the last lines of its log rather than guessing.

## Rules

- Never edit a run's files after it started — yours or the workbench's — and never delete or stop a run unless the user asks.
- Paths come from `$LF paths`; datasets go in `datasetsDir`, registered; code stays outside the work folder.
- Never print or write a token or key: not in a YAML, not in a command line you echo, not in a log.
