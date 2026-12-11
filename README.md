# penguin-harness-llm-dev

Router Lab 用 PenguinHarness 微调 Qwen3.5-0.8B，让它逐题选择由 hy4-flash 或 hy4 作答。在同一批题上比较全用 hy4-flash、全用 hy4 和按题分流的准确率与费用。训练题、验证题、测试题以及两个答题模型的历史作答和费用都在[实验数据目录](router-lab/data/)。

## 在 PenguinHarness 中一句话启动

在显卡机器上打开默认 Agent 的对话（新装的 PenguinHarness 打开的就是它，需已配置模型服务），整段复制下面的提示词。Agent 会先给自己安装 `use-llamafactory` 插件，再调用仓库的 GPU 脚本，完成 **3 轮微调、300 题评估和中文实验报告**。

```text
请先给当前 Agent 安装 use-llamafactory 0.5.0 插件：运行 penguin plugin install @penguinharness/use-llamafactory@0.5.0
（插件市场不可用时，下载 https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz 后安装该文件），
再运行 penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID"。装好后告诉我，并读取这个 Skill 的 SKILL.md。
然后用 use-llamafactory 复现 Router Lab，并写一份中文实验报告。在新的工作目录中克隆
https://github.com/Prism-Shadow/penguin-harness-llm-dev 并检出 router-lab-manual-v1.3。
从仓库根目录运行 router-lab/scripts/reproduce_train.sh router-lab/configs/train/sweep/s-lora16.yaml。
GPU 指定一张空闲卡，IMAGE 指定兼容的 LlamaFactory 镜像，TEST_SET=router_test。
用 800 道题微调 3 轮，按 200 道验证题的 AUC 选检查点，在验证集上定阈值，再评估 300 道测试题。
读取本次工作目录的 report.json 和 metrics/s-lora16.test.json。用 Markdown 表格对比全用 hy4、全用 hy4-flash 和本次路由，每行列出答对题数、准确率、答题总费用（元）和相对全用 hy4 的节省率。
用 router-lab/results/main.json 中的 s-lora16 对照本次路由结果，注明题数、所选检查点和阈值。将报告保存为同目录的 report.md，返回报告路径。
```

**首次运行**需要 Linux、NVIDIA GPU、Docker 与 NVIDIA Container Toolkit、`uv` 和兼容的 LlamaFactory 镜像。手册基于 PenguinHarness 0.2.22 与 use-llamafactory 0.5.0（截图摄于 0.4.0；0.5.0 只新增昇腾 NPU 支持，NVIDIA GPU 上的步骤不变）。默认配方推荐至少 24 GB 显存，磁盘预留 45 GB。[GPU 环境与镜像](router-lab/README.md#reproduce)

## 按手册分步运行

两条路径任选一条。桌面工作台适合查看配置清单和训练曲线，服务器命令行适合先用 30 步训练验证流程。

<details>
<summary>路径 A · 桌面工作台 · 3 轮训练 → 300 题评估 → 报告</summary>

1. **安装插件。** 在显卡机器上打开默认 Agent 的对话，发送以下消息。装好后，侧栏出现 LlamaFactory 工作台。

   ```text
   请先给当前 Agent 安装 use-llamafactory 0.5.0 插件：运行 penguin plugin install @penguinharness/use-llamafactory@0.5.0
   （插件市场不可用时，下载 https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz 后安装该文件），
   再运行 penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID"。装好后告诉我，并读取这个 Skill 的 SKILL.md。
   ```

2. **生成训练清单。** 在 LlamaFactory 工作台的「新建训练」中发送以下消息。若使用 16 GB 显卡，把提示词中的批大小改为 1、梯度累积改为 16。

   ```text
   从 GitHub 的 Prism-Shadow/penguin-harness-llm-dev 仓库检出 router-lab-manual-v1.3，
   把 router-lab/data/llamafactory 中的 router_train.json 和 router_val.json 放进我的数据集。
   用 router_train 对 Qwen/Qwen3.5-0.8B 做 LoRA 微调，rank 16、alpha 32、dropout 0.05，作用于全部线性层。
   采用 s-lora16 配方，学习率 1e-4，训练 3 轮，批大小 2，梯度累积 8，截断长度 2048。
   用 router_val 每 25 步验证并保存，只用一张空闲 GPU。任务名为 router-lora-1，请先给我配置清单。
   ```

3. **启动并评估。** 核对清单中的 800 条训练数据、200 条验证数据和 GPU 编号，点「确认并开始训练」。完成后，从任务详情复制训练输出目录。在同一台机器上给该 Agent 新建对话，打开相同标签的仓库根目录，把实际路径和下面的提示词一起发送。

   ```text
   请评估 router-lora-1。先复制我提供的训练输出目录，在副本上运行评估，以保留全部原始检查点。
   沿用训练时的 GPU 和镜像，设置 TEST_SET=router_test。运行 router-lab/scripts/04_evaluate.sh，
   传入 router-lab/configs/train/sweep/s-lora16.yaml 和副本的绝对路径。
   读取本次工作目录的 report.json 和 metrics/s-lora16.test.json，用 Markdown 表格列出三种答题策略的答对题数、准确率、答题总费用（元）和节省率，
   以全用 hy4 为节省率基准，再与 router-lab/results/main.json 中的 s-lora16 参考结果对照。在该目录写一份中文 report.md，返回报告路径。
   ```

如需按手册比较学习率，可在已完成的任务页点「RSI 自进化 → 开始」，对照基线和两轮试验的验证 Loss。

</details>

<details>
<summary>路径 B · 服务器命令行 · 30 步训练 → 50 题快测 → 报告</summary>

在显卡服务器上启动 `penguin server`。已检出 `router-lab-manual-v1.3` 的读者可直接在仓库根目录执行最后一行，它打开默认 Agent 的对话。[CLI 安装与模型配置](router-lab/manual/README.md#copy-and-paste)

```bash
git clone --depth 1 --branch router-lab-manual-v1.3 https://github.com/Prism-Shadow/penguin-harness-llm-dev
cd penguin-harness-llm-dev
penguin chat --workspace .
```

1. **安装插件。** 在打开的 Agent 对话中发送以下消息。

   ```text
   请先给当前 Agent 安装 use-llamafactory 0.5.0 插件：运行 penguin plugin install @penguinharness/use-llamafactory@0.5.0
   （插件市场不可用时，下载 https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/download/use-llamafactory-v0.5.0/penguinharness-use-llamafactory-0.5.0.tgz 后安装该文件），
   再运行 penguin agent plugin add use-llamafactory --agent-id "$PENGUIN_AGENT_ID"。装好后告诉我，并读取这个 Skill 的 SKILL.md。
   ```

2. **训练 30 步。** 在同一对话中继续。

   ```text
   请用 use-llamafactory 按 router-lab/configs/train/sweep/s-lora16.yaml 微调 Qwen/Qwen3.5-0.8B。
   从 router-lab/data/llamafactory 导入 router_train 和 router_val。只用一张空闲 GPU，训练 30 步，每步记录 Loss，每 15 步验证并保存。
   任务名为 s-lora16-smoke。完成后告诉我训练和验证 Loss、GPU 编号、镜像名和训练输出目录。
   ```

3. **评估同一批 50 题。** 在同一对话中继续。若已退出，用 `penguin session ls` 查找训练会话，将实际 ID 代入 `penguin chat --resume <会话ID>` 即可恢复。

   ```text
   请复制刚才的训练输出目录，沿用训练时的 GPU 和镜像，设置 TEST_SET=router_test_50。
   运行 router-lab/scripts/04_evaluate.sh，传入 router-lab/configs/train/sweep/s-lora16.yaml 和副本的绝对路径。
   读取本次工作目录的 report.json，用 Markdown 表格并列展示本次运行和仓库参考模型在同一批 50 题上的准确率与节省率。
   将这次快测写成同目录的中文 report.md，返回报告路径。
   ```

</details>

## 主要结果（300 道测试题）

手册复现的 `s-lora16` 把 88 道题交给了 hy4-flash。与全用 hy4 相比，**少花 2.56 元（17.4%），少答对 5 题**。

| 答题策略 | 答对题数 | 准确率 | 总费用（元） | 费用节省率 |
| :--- | ---: | ---: | ---: | ---: |
| 全用 hy4 | 217 | 72.3% | 14.76 | 0.0% |
| 全用 hy4-flash | 182 | 60.7% | 0.04 | 99.7% |
| **按题分流（`s-lora16`）** | **212** | **70.7%** | **12.20** | **17.4%** |

费用只计答题模型的推理开销，节省率以全用 hy4 为基准。在 200 道验证题上，先保留准确率比基准最多低 1 个百分点的阈值，再选费用最低的一个。固定阈值后，路由在这 300 道测试题上的准确率比基准低 1.7 个百分点。

<details>
<summary>展开完整对照表 · 其他微调配方、理想路由与测试 AUC</summary>

| 策略或配方 | 准确率 | 较基准（百分点） | 总费用（元） | 费用节省率 | 交给 hy4 | 测试 AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全用 hy4（基准） | 72.3% | 0.0 | 14.76 | 0.0% | 100.0% | — |
| 全用 hy4-flash | 60.7% | −11.7 | 0.04 | 99.7% | 0.0% | — |
| **`s-lora16`（手册配方）** | **70.7%** | **−1.7** | **12.20** | **17.4%** | **70.7%** | **0.711** |
| `base-1`（全量微调） | 72.0% | −0.3 | 11.80 | 20.1% | 68.7% | 0.699 |
| `b1-l64-lr5e5-e5` | 70.7% | −1.7 | 11.67 | 20.9% | 64.3% | 0.705 |
| 用真实难度标签分流 | 75.3% | +3.0 | 6.91 | 53.2% | 31.3% | 0.990 |
| 预知 flash 首答对错（Oracle） | 81.0% | +8.7 | 8.47 | 42.6% | 39.3% | — |

`b1-l64-lr5e5-e5` 在 14 组配方中的**验证 AUC** 最高，表中列的是各配方的**测试 AUC**。最后两行用已知标签或作答结果计算，作为理想条件下的参照。

</details>

[300 题原始结果](router-lab/results/main.json) · [准确率与费用图](router-lab/results/figures/cost_accuracy.svg) · [50 题快测参考表](router-lab/results/test_50.md)

## 实验材料

- **教学手册**　[中文 GPU 版 Word 手册](router-lab/manual/handouts/Router-Lab-Manual-ZH-CN.docx) · [PPT](router-lab/manual/handouts/Router-Lab-Manual-ZH-CN.pptx) · [PDF](router-lab/manual/handouts/Router-Lab-Manual-ZH-CN.pdf) · [v1.3 发布版课件](https://github.com/Prism-Shadow/penguin-harness-llm-dev/releases/tag/router-lab-manual-v1.3) · [English walkthrough and prompts](router-lab/manual/README.md#copy-and-paste)
- **数据与复现**　[数据来源、划分与许可](router-lab/data/README.md) · [训练配方](router-lab/configs/train/sweep/s-lora16.yaml) · [复算参考结果](router-lab/README.md#reproduce)
- **插件**　[use-llamafactory 源码与使用说明](plugins/use-llamafactory/)

代码采用 [Apache-2.0](LICENSE) 许可证。
