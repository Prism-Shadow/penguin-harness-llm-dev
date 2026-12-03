/**
 * Every word the page shows, in both languages. `Strings` is the shape: a key added to one
 * dictionary and not the other is a type error.
 */
import type { RunStatus } from "./types.js";

export type TabKey = "runs" | "curves" | "config" | "results" | "log";

export interface Strings {
  lang: "zh" | "en";
  app: { loading: string; loadFailed: string; retry: string; runsRoot: string; copyPath: string };
  tabs: Record<TabKey, string>;
  status: Record<RunStatus, string>;
  pick: { run: string; noRun: string; compare: string; smoothing: string };
  empty: { title: string; description: string; example: string };
  runs: {
    name: string;
    model: string;
    stage: string;
    method: string;
    status: string;
    progress: string;
    loss: string;
    bestEval: string;
    updated: string;
    open: (run: string) => string;
  };
  curves: {
    loss: string;
    evalLoss: string;
    lr: string;
    gradNorm: string;
    step: string;
    noPoints: string;
    noGradNorm: string;
    rawHint: string;
    thinned: string;
    truncated: string;
    remaining: (time: string) => string;
  };
  config: { missing: string; missingHint: string; truncated: string };
  results: {
    metrics: string;
    metric: string;
    value: string;
    predictions: string;
    shown: (shown: number, total: number | null) => string;
    prompt: string;
    predict: string;
    label: string;
    none: string;
    noneRunning: string;
  };
  log: { missing: string; missingHint: string; truncated: string; empty: string };
  noRunSelected: string;
  runGone: string;
}

const en: Strings = {
  lang: "en",
  app: {
    loading: "Loading runs",
    loadFailed: "The runs could not be loaded",
    retry: "Try again",
    runsRoot: "Runs folder",
    copyPath: "Copy the runs folder path",
  },
  tabs: { runs: "Runs", curves: "Curves", config: "Config", results: "Results", log: "Log" },
  status: { running: "Running", done: "Done", failed: "Failed", stopped: "Stopped" },
  pick: { run: "Run", noRun: "No runs", compare: "Compare", smoothing: "Smoothing" },
  empty: {
    title: "No runs yet",
    description:
      "Ask the Agent to fine-tune a model with LlamaFactory. It writes each run into the runs folder below, and the run shows up here with its curves while it trains.",
    example: "For example: “Fine-tune Qwen/Qwen3.5-0.8B with LoRA on LlamaFactory's alpaca_en_demo dataset for 30 steps.”",
  },
  runs: {
    name: "Run",
    model: "Model",
    stage: "Stage",
    method: "Method",
    status: "Status",
    progress: "Step",
    loss: "Loss",
    bestEval: "Best eval loss",
    updated: "Updated",
    open: (run) => `Open the curves of ${run}`,
  },
  curves: {
    loss: "Training loss",
    evalLoss: "Eval loss",
    lr: "Learning rate",
    gradNorm: "Gradient norm",
    step: "Step",
    noPoints: "No points yet",
    noGradNorm: "No gradient norm logged yet",
    rawHint: "Faint lines are the raw values.",
    thinned: "Long runs are thinned to 2,000 points per curve.",
    truncated: "The trainer log is longer than the workbench reads: these are its newest steps.",
    remaining: (time) => `${time} left`,
  },
  config: {
    missing: "This run has no config.yaml",
    missingHint: "Save the YAML a run is started with as config.yaml in its folder to see it here.",
    truncated: "Only the beginning of a long file is shown.",
  },
  results: {
    metrics: "Metrics",
    metric: "Metric",
    value: "Value",
    predictions: "Sample predictions",
    shown: (shown, total) => (total === null ? `First ${shown}` : `First ${shown} of ${total.toLocaleString("en-US")}`),
    prompt: "Prompt",
    predict: "Prediction",
    label: "Label",
    none: "No results in this run",
    noneRunning: "LlamaFactory writes the results when the run ends.",
  },
  log: {
    missing: "This run has no running_log.txt",
    missingHint: "Start LlamaFactory with its output redirected to running_log.txt in the run's folder to follow it here.",
    truncated: "The end of the log",
    empty: "The log is empty so far.",
  },
  noRunSelected: "Pick a run",
  runGone: "This run is no longer in the runs folder.",
};

const zh: Strings = {
  lang: "zh",
  app: {
    loading: "正在读取训练记录",
    loadFailed: "无法读取训练记录",
    retry: "重试",
    runsRoot: "训练目录",
    copyPath: "复制训练目录路径",
  },
  tabs: { runs: "训练记录", curves: "曲线", config: "配置", results: "结果", log: "日志" },
  status: { running: "运行中", done: "已完成", failed: "失败", stopped: "已停止" },
  pick: { run: "训练", noRun: "暂无训练", compare: "对比", smoothing: "平滑" },
  empty: {
    title: "还没有训练记录",
    description: "让 Agent 用 LlamaFactory 微调一个模型。每次训练都写进下面的训练目录，训练过程中这里就会出现它的记录和曲线。",
    example: "例如：「用 LlamaFactory 自带的 alpaca_en_demo 数据集对 Qwen/Qwen3.5-0.8B 做 30 步 LoRA 微调。」",
  },
  runs: {
    name: "训练",
    model: "模型",
    stage: "阶段",
    method: "方法",
    status: "状态",
    progress: "步数",
    loss: "损失",
    bestEval: "最佳验证损失",
    updated: "更新时间",
    open: (run) => `查看 ${run} 的曲线`,
  },
  curves: {
    loss: "训练损失",
    evalLoss: "验证损失",
    lr: "学习率",
    gradNorm: "梯度范数",
    step: "步数",
    noPoints: "暂无数据",
    noGradNorm: "暂无梯度范数记录",
    rawHint: "浅色线为原始值。",
    thinned: "较长的训练每条曲线最多显示 2,000 个点。",
    truncated: "训练日志超出工作台读取的长度，这里显示的是最新的步数。",
    remaining: (time) => `剩余 ${time}`,
  },
  config: {
    missing: "这次训练没有 config.yaml",
    missingHint: "把启动训练用的 YAML 以 config.yaml 保存在训练目录里，就能在这里查看。",
    truncated: "文件较长，只显示开头部分。",
  },
  results: {
    metrics: "指标",
    metric: "指标",
    value: "值",
    predictions: "预测样例",
    shown: (shown, total) => (total === null ? `前 ${shown} 条` : `前 ${shown} 条，共 ${total.toLocaleString("zh-CN")} 条`),
    prompt: "输入",
    predict: "预测",
    label: "标注",
    none: "这次训练还没有结果",
    noneRunning: "LlamaFactory 会在训练结束时写入结果。",
  },
  log: {
    missing: "这次训练没有 running_log.txt",
    missingHint: "启动 LlamaFactory 时把输出重定向到训练目录下的 running_log.txt，就能在这里跟踪日志。",
    truncated: "日志末尾",
    empty: "日志暂时为空。",
  },
  noRunSelected: "请选择一次训练",
  runGone: "这次训练已不在训练目录中。",
};

export const DICTIONARIES: Record<"zh" | "en", Strings> = { zh, en };
