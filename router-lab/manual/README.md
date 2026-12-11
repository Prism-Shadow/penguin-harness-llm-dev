# Router Lab: a lab manual (v1.3.4)

A step-by-step slide deck, in English and Chinese, for training Router Lab's router yourself: a
small model that judges how hard a question is and picks the model to answer it. You fine-tune
Qwen3.5-0.8B with LlamaFactory, then evaluate how much it saves. The deck has two complete paths:
the PenguinHarness desktop app with its LlamaFactory workbench (path A), with the GPU in your
computer or in a remote server connected under Machines, or the command line over SSH (path B),
which ends with a quick evaluation on 50 test questions. Each slide is one step; the Agent installs
its plugin, places the data, configures the run, prepares the environment and evaluates. Every
screen and terminal output in it comes from a real run.

![Path A, step A9: check the run checklist the Agent prepared, change what is wrong](docs/preview-en-a9.png)
![Path B, step B6: ask the Agent to evaluate on 50 questions](docs/preview-en-b6.png)

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make test      # checks the sources: slots, translations, typography, fonts, pictures
make build     # dist/Router-Lab-Manual-EN.{pptx,pdf} and dist/Router-Lab-Manual-ZH-CN.{pptx,pdf}
make preview   # every PDF page as a PNG under dist/
```

The PDF needs LibreOffice (`soffice` on `PATH`, or `make build OFFICE=/path/to/soffice`) and the
fonts named in `src/theme/fonts.json`: Inter, Noto Sans CJK SC and JetBrains Mono. It also needs
LibreOffice's Python (`python3-uno` on Debian and Ubuntu; bundled on macOS and Windows), which
turns off LibreOffice's automatic gap between Latin text and full-width punctuation in the
Chinese PDF. The words live
in `src/deck.json` (chapters and order) and `src/slides/en/*.json`, with the Chinese text in
`src/slides/zh-CN/`; the pictures in `assets/`; the slide designs in `src/layouts/`. The
PenguinHarness logo comes from the PenguinHarness logo kit (`assets/logo/` in
Prism-Shadow/penguin-harness): `assets/penguinharness-logo-on-{light,dark}.svg` are its SVG files
and the PNGs beside them its 2400-pixel PNGs, unchanged. Light is for white pages, dark for dark
ones. The four
page images in `docs/` come from `make preview`; copy them again after a visible change.

## Copy and paste

The commands and messages of the manual, without prompts or line breaks, so they paste cleanly.
Change the GPU index if GPU 0 is busy.

Path A, step A6 (a new chat with LlamaFactory Lab; the Agent installs its plugin on itself):

```text
First install the use-llamafactory 0.5.0 plugin on the current Agent: run penguin plugin install @penguinharness/use-llamafactory@0.5.0 (if the plugin market is unavailable, download https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz and install that file), then run penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID". Tell me when it is installed, and read the Skill's SKILL.md.
```

If the GPU server cannot reach GitHub, import the plugin by hand instead, as the notes of step A6
describe.

Path A, step A8 (the workbench's message box):

```text
Put router_train.json and router_val.json from router-lab/data/llamafactory in the GitHub repo Prism-Shadow/penguin-harness-llm-dev into my datasets, then set up a LoRA fine-tune of Qwen3.5-0.8B on router_train: rank 16, alpha 32, dropout 0.05 on all linear layers, learning rate 1e-4, 3 epochs, batch size 2, gradient accumulation 8, cutoff length 2048, validate on router_val, save every 25 steps, GPU 0 only, run name router-lora-1.
```

This is the repository's s-lora16 recipe. For the full fine-tune shown for comparison (base-1), ask
for "a full fine-tune" at learning rate 1e-5 instead, and plan on a 32 GB GPU.

Path A, step A14 (a new chat with LlamaFactory Lab, in an empty folder):

```text
Clone https://github.com/Prism-Shadow/penguin-harness-llm-dev here. Then evaluate my workbench run router-lora-1 with router-lab/scripts/04_evaluate.sh and router-lab/configs/train/sweep/s-lora16.yaml on GPU 0 only, and compare the result with s-lora16 in router-lab/results/sweep.json.
```

Path B, steps B1 and B2 (on the GPU server):

```sh
curl -fsSL https://penguin.ooo/install.sh | sh
penguin -v
penguin config model add --provider deepseek --model-id deepseek-flash --api-key YOUR_KEY --set-default
```

Then run `penguin server` in a second SSH window or a tmux pane and leave it running. Back in the
first window, step B3 and the chat of step B4, with the default Agent:

```sh
git clone https://github.com/Prism-Shadow/penguin-harness-llm-dev
cd penguin-harness-llm-dev
penguin chat --workspace .
```

Path B, step B4 (the first message in `penguin chat`; the same as step A6):

```text
First install the use-llamafactory 0.5.0 plugin on the current Agent: run penguin plugin install @penguinharness/use-llamafactory@0.5.0 (if the plugin market is unavailable, download https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz and install that file), then run penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID". Tell me when it is installed, and read the Skill's SKILL.md.
```

Path B, step B5 (the same chat):

```text
Use your use-llamafactory Skill to train the router in router-lab/ of this repository: a LoRA fine-tune of Qwen/Qwen3.5-0.8B on router_train, evaluated on router_val (both in router-lab/data/llamafactory, next to their dataset_info.json). It is a quick smoke test, so keep it tiny: 30 steps, eval and save every 15 steps, a loss every step, everything else as in router-lab/configs/train/sweep/s-lora16.yaml. Use GPU 0 only. Name the run s-lora16-smoke, follow it until it ends, then tell me the final train loss, the eval losses and where the run's folder is.
```

Path B, step B6 (the same chat; `penguin chat --resume <id>` picks it up again):

```text
Now evaluate this run on router-lab's 50-question smoke set: TEST_SET=router_test_50 GPU=0 router-lab/scripts/04_evaluate.sh router-lab/configs/train/sweep/s-lora16.yaml <the run's folder>. It prints one JSON line with the rerun beside the committed s-lora16 numbers for the same 50 questions; show the two side by side in a short table. GPU 0 only.
```

## 中文

一份中英双语的分步实验幻灯片（1.3.4 版），带你亲手训练 Router Lab 里那个「判断题目难不难、自动选模型的
小模型」：用 LlamaFactory 微调 Qwen3.5-0.8B，再评估它能省下多少费用。手册包含两条完整路径：
PenguinHarness 桌面端及其 LlamaFactory 工作台（路径 A），显卡可以在你的电脑上，也可以在通过「机器」
连接的远程服务器上；或通过 SSH 只用命令行（路径 B），最后在 50 道测试题上快速评估。每页只讲一步；
装插件、放数据、配置训练、准备环境和评估都交给 Agent。其中的每个界面和每段终端输出都来自真实运行。

![概览：你要做出什么](docs/preview-zh-overview.png)
![路径 A 第 A12 步：训练失败时，让 AI 看看](docs/preview-zh-a12.png)

构建方法见上面的命令：`make test` 检查源文件，`make build` 在 `dist/` 下生成两种语言的
PPTX 和 PDF，`make preview` 把 PDF 的每一页转成 PNG。生成 PDF 需要 LibreOffice，以及
`src/theme/fonts.json` 中列出的字体（Inter、Noto Sans CJK SC 和 JetBrains Mono）；还需要
LibreOffice 的 Python（Debian 和 Ubuntu 上是 `python3-uno`，macOS 和 Windows 版自带），用来
关掉 LibreOffice 在西文和全角标点之间自动加的空隙。文字在
`src/deck.json` 和 `src/slides/` 下，图片在 `assets/` 下，版式在 `src/layouts/` 下。PenguinHarness
标志取自 PenguinHarness 标志素材包（Prism-Shadow/penguin-harness 的 `assets/logo/`）：
`assets/penguinharness-logo-on-{light,dark}.svg` 即素材包的 SVG，同名 PNG 是其 2400 像素 PNG，均未改动。
light 用于白色页面，dark 用于深色页面。`docs/` 中的
四张页面图来自 `make preview`，页面有可见改动时需重新复制。

### 复制粘贴

手册里的命令和要输入的话都在上面的「Copy and paste」一节，去掉了提示符和换行，可以直接粘贴。
路径 A 第 A6 步和路径 B 第 B4 步让 Agent 给自己安装插件，也可以用中文（与仓库 README 一句话启动的提示词相同）：

```text
请先给当前 Agent 安装 use-llamafactory 0.5.0 插件：运行 penguin plugin install @penguinharness/use-llamafactory@0.5.0（插件市场不可用时，下载 https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz 后安装该文件），再运行 penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID"。装好后告诉我，并读取这个 Skill 的 SKILL.md。
```

路径 A 第 A8 步也可以用中文：

```text
把 GitHub 上 Prism-Shadow/penguin-harness-llm-dev 仓库 router-lab/data/llamafactory 里的 router_train.json 和 router_val.json 放进我的数据集，然后用 router_train 以 LoRA 微调 Qwen3.5-0.8B：秩 16，alpha 32，dropout 0.05，作用于全部线性层，学习率 1e-4，3 个 epoch，批大小 2，梯度累积 8，截断长度 2048，用 router_val 验证，每 25 步保存一次，只用 GPU 0，训练名称 router-lora-1。
```

路径 A 第 A14 步：

```text
把 https://github.com/Prism-Shadow/penguin-harness-llm-dev 克隆到这里，再用 router-lab/scripts/04_evaluate.sh 和 router-lab/configs/train/sweep/s-lora16.yaml 评估我在工作台训练的 router-lora-1，只用 GPU 0，并和 router-lab/results/sweep.json 里的 s-lora16 对比。请用中文回答。
```
