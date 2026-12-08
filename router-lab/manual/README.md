# Router Lab: a lab manual

A step-by-step slide deck, in English and Chinese, for training the Router Lab difficulty router
yourself: fine-tune Qwen3.5-0.8B with LlamaFactory, then evaluate how much it saves. It has two
complete paths, the PenguinHarness desktop app with its LlamaFactory workbench (path A) or the
command line over SSH (path B), and every screen and terminal output in it comes from a real run.

![Path A, step A8: let AI fill in the training settings](docs/preview-en-a8.png)
![Path B, step B5: ask the Agent to train](docs/preview-en-b5.png)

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

一份中英双语的分步实验幻灯片，带你亲手训练 Router Lab 的难度路由模型：用 LlamaFactory 微调
Qwen3.5-0.8B，再评估它能省下多少费用。手册包含两条完整路径：PenguinHarness 桌面端及其
LlamaFactory 工作台（路径 A），或通过 SSH 只用命令行（路径 B）。其中的每个界面和每段终端输出
都来自真实运行。

![概览：你要做出什么](docs/preview-zh-overview.png)
![路径 A 第 A11 步：看懂训练曲线](docs/preview-zh-a11.png)

构建方法见上面的命令：`make test` 检查源文件，`make build` 在 `dist/` 下生成两种语言的
PPTX 和 PDF，`make preview` 把 PDF 的每一页转成 PNG。生成 PDF 需要 LibreOffice，以及
`src/theme/fonts.json` 中列出的字体（Inter、Noto Sans CJK SC 和 JetBrains Mono）。文字在
`src/deck.json` 和 `src/slides/` 下，图片在 `assets/` 下，版式在 `src/layouts/` 下。`docs/` 中的
四张页面图来自 `make preview`，页面有可见改动时需重新复制。
