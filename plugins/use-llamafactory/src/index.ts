/**
 * @penguinharness/use-llamafactory — LlamaFactory for PenguinHarness.
 *
 * Everything this plugin carries, declared for the plugin library. Data only: the class has no
 * body and the package no entry point; `build` writes this literal into `ifaces.json`.
 *
 *   PluginLibraryModule.cards       the card
 *   PluginLibraryModule.skills      use-llamafactory: how the Agent runs llamafactory-cli itself —
 *                                   the YAML, the launch (CLI or Docker), watching, failures
 *   PluginLibraryModule.workbenches workbenches/llamaboard: a training app — a conversation with
 *                                   the Agent that brings data in and fills the launch form, a
 *                                   work folder the user chooses, a task list of every run, a
 *                                   task's curves, config, results and log, AI reading a failure,
 *                                   and Retrain
 *
 * The workbench starts runs itself when the user clicks Start (Docker or llamafactory-cli,
 * detached); the Agent is asked only for judgement and for bringing data in. The Agent's own runs
 * share its runs root.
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
          "LlamaFactory 微调工作台：告诉 AI 想训练什么、用什么数据，它会把数据放进你的数据集并登记好，再填好训练配置；也可以直接在表单里设置模型、数据集、LoRA 和训练参数。可以自己选定工作目录，训练记录和数据集都放在那里。一键在 GPU 上启动训练（Docker 或 llamafactory-cli，支持 RTX 50 系列），在任务列表里查看所有训练的进度，打开任务查看损失曲线、配置、结果和日志；训练失败时让 AI 分析原因并给出修正后的配置，一键重新训练。附带的 Skill 也让 Agent 能在对话里直接驱动 LlamaFactory。",
        shortDescription: "Fine-tune models with LlamaFactory: start runs, follow them, retrain.",
        shortDescriptionZh: "用 LlamaFactory 微调模型：启动训练、跟踪进度、修改配置重新训练。",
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
