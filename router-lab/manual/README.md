# Router Lab: a lab manual (v1.1)

A step-by-step slide deck, in English and Chinese, for training Router Lab's router yourself: a
small model that judges how hard a question is and picks the model to answer it. You fine-tune
Qwen3.5-0.8B with LlamaFactory, then evaluate how much it saves. The deck has two complete paths:
the PenguinHarness desktop app with its LlamaFactory workbench (path A), with the GPU in your
computer or in a remote server connected under Machines, or the command line over SSH (path B),
which ends with a quick evaluation on 50 test questions. Each slide is one step; the Agent places
the data, configures the run, prepares the environment and evaluates. Every screen and terminal
output in it comes from a real run.

![Path A, step A9: check the run checklist the Agent prepared, change what is wrong](docs/preview-en-a9.png)
![Path B, step B6: ask the Agent to evaluate on 50 questions](docs/preview-en-b6.png)

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make test      # checks the sources: slots, translations, typography, fonts, pictures
make build     # dist/Router-Lab-Manual-EN.{pptx,pdf} and dist/Router-Lab-Manual-ZH-CN.{pptx,pdf}
make preview   # every PDF page as a PNG under dist/
```

The PDF needs LibreOffice (`soffice` on `PATH`, or `make build OFFICE=/path/to/soffice`) and the
fonts named in `src/theme/fonts.json`: Inter, Noto Sans CJK SC and JetBrains Mono. The words live
in `src/deck.json` (chapters and order) and `src/slides/en/*.json`, with the Chinese text in
`src/slides/zh-CN/`; the pictures in `assets/`; the slide designs in `src/layouts/`. The four
page images in `docs/` come from `make preview`; copy them again after a visible change.

## 中文

一份中英双语的分步实验幻灯片（1.1 版），带你亲手训练 Router Lab 里那个「判断题目难不难、自动选模型的
小模型」：用 LlamaFactory 微调 Qwen3.5-0.8B，再评估它能省下多少费用。手册包含两条完整路径：
PenguinHarness 桌面端及其 LlamaFactory 工作台（路径 A），显卡可以在你的电脑上，也可以在通过「机器」
连接的远程服务器上；或通过 SSH 只用命令行（路径 B），最后在 50 道测试题上快速评估。每页只讲一步；
放数据、配置训练、准备环境和评估都交给 Agent。其中的每个界面和每段终端输出都来自真实运行。

![概览：你要做出什么](docs/preview-zh-overview.png)
![路径 A 第 A12 步：训练失败时，让 AI 看看](docs/preview-zh-a12.png)

构建方法见上面的命令：`make test` 检查源文件，`make build` 在 `dist/` 下生成两种语言的
PPTX 和 PDF，`make preview` 把 PDF 的每一页转成 PNG。生成 PDF 需要 LibreOffice，以及
`src/theme/fonts.json` 中列出的字体（Inter、Noto Sans CJK SC 和 JetBrains Mono）。文字在
`src/deck.json` 和 `src/slides/` 下，图片在 `assets/` 下，版式在 `src/layouts/` 下。`docs/` 中的
四张页面图来自 `make preview`，页面有可见改动时需重新复制。
