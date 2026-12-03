/**
 * @penguinharness/use-llamafactory — LlamaFactory for PenguinHarness.
 *
 * Everything this plugin carries, declared for the plugin library. Data only: the class has no
 * body and the package no entry point; `build` writes this literal into `ifaces.json`.
 *
 *   PluginLibraryModule.cards       the card
 *   PluginLibraryModule.skills      use-llamafactory: how the Agent runs llamafactory-cli itself —
 *                                   the YAML, the launch (CLI or Docker), watching, failures
 *   PluginLibraryModule.workbenches workbenches/llamaboard: a read-only, LlamaBoard-style view of
 *                                   the runs under its runs root — runs, curves, config, results, log
 *
 * The workbench launches nothing: the Agent starts every run, and the handler only reads the
 * files LlamaFactory writes into each run's output_dir.
 */
import { Component } from "@prismshadow/penguin-core/plugin";
import type { Plugin } from "@prismshadow/penguin-core/plugin";

@Component({
  contributes: {
    "PluginLibraryModule.cards": [
      {
        id: "use-llamafactory.card",
        title: "LlamaFactory",
        titleZh: "LlamaFactory",
        descriptionZh:
          "LlamaFactory 微调：Skill 让 Agent 自己用 llamafactory-cli 微调、评估、合并和部署模型——编写 YAML、在 GPU 上后台启动（本机 CLI 或 Docker，含 RTX 50 系列）、跟踪进度、读懂报错；只读的工作台仿照 LlamaBoard，展示每次训练的列表、损失曲线、配置、结果和日志。",
        shortDescription: "Let the Agent fine-tune models with LlamaFactory and watch the curves.",
        shortDescriptionZh: "让 Agent 用 LlamaFactory 微调模型，并查看训练曲线。",
        category: "ai-app-development",
        icon: "icon.svg",
        preinstall: false,
        onboarding: "llamaboard",
        references: ["https://github.com/hiyouga/LlamaFactory"],
        quickStart: {
          prompt:
            "Fine-tune Qwen/Qwen3.5-0.8B with LoRA on LlamaFactory's alpaca_en_demo dataset for 30 steps, and tell me when the curves are up in the LlamaFactory tab.",
          promptZh:
            "用 LlamaFactory 自带的 alpaca_en_demo 数据集对 Qwen/Qwen3.5-0.8B 做 30 步 LoRA 微调，曲线出来后告诉我去 LlamaFactory 标签页查看。",
          skills: ["use-llamafactory"],
        },
      },
    ],
    "PluginLibraryModule.skills": [
      { id: "use-llamafactory.skill.use-llamafactory", name: "use-llamafactory", path: "skills/use-llamafactory" },
    ],
    "PluginLibraryModule.workbenches": [
      { id: "use-llamafactory.workbench.llamaboard", name: "llamaboard", path: "workbenches/llamaboard" },
    ],
  },
})
export class UseLlamaFactoryPlugin {}

export default { modules: [UseLlamaFactoryPlugin] } satisfies Plugin;
