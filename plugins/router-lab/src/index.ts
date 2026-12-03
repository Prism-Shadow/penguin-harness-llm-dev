/**
 * @penguinharness/router-lab — Router Lab: a LlamaBoard-style workbench whose Agent post-trains
 * Qwen3.5-0.8B with LlamaFactory into a difficulty router (question in, a score in [0, 1] out;
 * above the threshold goes to hy4, the rest to hy4-flash), then evaluates, deploys and tests it.
 *
 * Everything this plugin carries, declared for the plugin library. Data only: the class has no
 * body and the package no entry point; `build` writes this literal into `ifaces.json`.
 *
 *   PluginLibraryModule.cards       the card
 *   PluginLibraryModule.skills      router-lab: how the workbench's Agent drives the loop
 *   PluginLibraryModule.workbenches workbenches/router_lab: the handler (jobs, runs, deploy) and
 *                                   its four-tab page
 *
 * The package also ships `pipeline/` (the Python CLI the jobs run), `tools/` and `data/` (the
 * bundled dataset snapshot), which the workbench's handler finds through the plugin prefix.
 */
import { Component } from "@prismshadow/penguin-core/plugin";
import type { Plugin } from "@prismshadow/penguin-core/plugin";

@Component({
  contributes: {
    "PluginLibraryModule.cards": [
      {
        id: "router-lab.card",
        title: "Router Lab",
        titleZh: "路由实验室",
        descriptionZh:
          "路由实验室：用 LlamaFactory 把 Qwen3.5-0.8B 训练成难度路由器——输入一个问题，输出 0 到 1 的难度分，高于阈值发往 hy4，其余发往 hy4-flash。工作台按 LlamaBoard 的结构分为数据、训练、评估、部署与测试四页；附带的 Skill 让 Agent 自主完成标注、训练、在验证集上改进、在测试集上评估一次、部署并报告节省的成本。",
        shortDescription:
          "Train a difficulty router with LlamaFactory and measure what it saves against all-hy4.",
        shortDescriptionZh: "用 LlamaFactory 训练难度路由器，测量它相对全部走 hy4 节省的成本。",
        category: "ai-app-development",
        icon: "icon.svg",
        preinstall: false,
        quickStart: {
          prompt:
            "Train the difficulty router on the bundled dataset, improve it on validation if needed, evaluate on test, deploy it, and report the cost savings.",
          promptZh:
            "用内置数据集训练难度路由器，必要时在验证集上改进，在测试集上评估，部署它，并报告节省的成本。",
          skills: ["router-lab"],
        },
      },
    ],
    "PluginLibraryModule.skills": [
      { id: "router-lab.skill.router-lab", name: "router-lab", path: "skills/router-lab" },
    ],
    "PluginLibraryModule.workbenches": [
      { id: "router-lab.workbench.router_lab", name: "router_lab", path: "workbenches/router_lab" },
    ],
  },
})
export class RouterLabPlugin {}

export default { modules: [RouterLabPlugin] } satisfies Plugin;
