/**
 * Every word the page shows, in both languages. `Strings` is the shape: a key added to one
 * dictionary and not the other is a type error.
 */
import type { RateHint, RowKey } from "./checklist.js";
import type { DetailTab } from "./place.js";
import type { AssistKind, DatasetFormat, EnvMissing, FailureKind, Problem, RunStatus, WorkFolderProblem } from "./types.js";

export type UploadErrorCode = "too_large" | "bad_name" | "not_json" | "empty" | "unknown_format";

export interface Strings {
  lang: "zh" | "en";
  app: { loading: string; loadFailed: string; retry: string };
  nav: { launch: string; tasks: string };
  status: Record<RunStatus, string>;
  launch: {
    heading: string;
    sub: string;
    promptLabel: string;
    promptPlaceholder: string;
    followUpPlaceholder: string;
    send: string;
    newChat: string;
    examples: string[];
    aiModel: string;
    defaultModel: string;
    retrainLine: (run: string) => string;
  };
  card: {
    title: string;
    rows: Record<RowKey, string>;
    epochs: (n: string) => string;
    steps: (n: string) => string;
    rowCount: (n: number) => string;
    pickDataset: string;
    pickGpu: string;
    changeDataset: string;
    noGpus: string;
    badNumber: string;
    badWhole: string;
    advanced: string;
    advancedHint: string;
    confirm: string;
    confirming: string;
    keepChanging: string;
    confirmHint: string;
    problems: string;
    older: string;
    started: (run: string) => string;
    /** A row the user changed from the Agent's checklist, in place of the Agent's reason. */
    changed: (now: string, was: string) => string;
    /** The rank row's value: the rank, and alpha when the config sets it. */
    rankAlpha: (rank: string, alpha: string) => string;
    /** Under the learning rate when it is outside the method's usual range (./checklist.ts rateHint). */
    rateHint: Record<RateHint, string>;
    /** Under the estimated time: it is the AI's guess, not a measurement. */
    estimateNote: string;
    /** The same, when the run downloads its model first, which the AI's estimate leaves out. */
    estimateNoteDownload: string;
  };
  field: {
    dataset: string;
    datasetBuiltin: string;
    datasetMine: string;
    datasetRows: (rows: number | null, format: DatasetFormat | null) => string;
    datasetStages: (stages: string[]) => string;
    datasetFolder: (path: string) => string;
    datasetEmpty: string;
    datasetUnregistered: string;
    upload: string;
    uploading: string;
    uploaded: (name: string, rows: number) => string;
    stages: Record<"sft" | "dpo" | "pt", string>;
    methods: Record<"lora" | "full", string>;
    epochs: string;
    steps: string;
    batch: string;
    accumulation: string;
    loraRank: string;
    loraAlpha: string;
    gpus: string;
    gpuMemory: (usedGb: string, totalGb: string) => string;
    gpuHeldBy: (run: string) => string;
    gpuInUse: string;
    stepUp: string;
    stepDown: string;
  };
  compare: { add: string; search: string; remove: (run: string) => string; none: string };
  formats: Record<DatasetFormat, string>;
  uploadError: (code: UploadErrorCode, limitMb: number) => string;
  problem: (p: Problem) => string;
  env: {
    checking: string;
    summary: (gpus: string, runner: string) => string;
    cli: string;
    docker: (image: string) => string;
    missing: Record<EnvMissing, string>;
    prepare: string;
    hubDown: string;
    gpusLine: (count: number, name: string) => string;
  };
  tasks: {
    name: string;
    model: string;
    method: string;
    status: string;
    progress: string;
    loss: string;
    started: string;
    actions: string;
    emptyTitle: string;
    emptyBody: string;
    newRun: string;
    dataset: string;
    count: (n: number) => string;
    starting: string;
    left: (time: string) => string;
    waitingFor: (gpus: string) => string;
    byAgent: string;
    open: (run: string) => string;
  };
  actions: {
    stop: string;
    retrain: string;
    delete: string;
    cancel: string;
    stopTitle: (run: string) => string;
    stopBody: string;
    deleteTitle: (run: string) => string;
    deleteBody: string;
    failed: (message: string) => string;
  };
  detail: { back: string; tabs: Record<DetailTab, string>; gone: string; gpus: (gpus: string) => string };
  failure: {
    kinds: Record<FailureKind, string>;
    /** Out of memory on a LoRA run, where "use LoRA" is no advice. */
    oomLora: string;
    askAi: string;
    noDraft: string;
    fixReady: string;
  };
  assist: {
    configuring: string;
    analyzing: string;
    preparing: string;
    stop: string;
    noSummary: string;
    noAnswer: string;
    reanalyze: string;
    failed: (error: string) => string;
    thinking: string;
    tools: Record<"command" | "read" | "write" | "search" | "other", string>;
    busy: string;
    you: string;
    ai: string;
    minutes: (n: number) => string;
  };
  approval: { title: string; why: string; allow: string; deny: string; waiting: string };
  rsi: {
    button: string;
    confirmTitle: (run: string) => string;
    confirmBody: string[];
    confirm: string;
    busy: string;
    title: string;
    rounds: (started: number, max: number) => string;
    stopped: string;
    ended: string;
    finished: string;
    stop: string;
    working: string;
    waiting: string;
    baseline: string;
    round: (n: number) => string;
    lr: (value: string) => string;
    missing: string;
    bestEval: string;
    best: string;
    bestHint: string;
    hypothesis: string;
    decision: string;
    afterRound: (n: number) => string;
    deciding: (round: number) => string;
    noConclusion: string;
    compare: (n: number) => string;
  };
  settings: {
    open: string;
    title: string;
    intro: string;
    current: string;
    isDefault: string;
    runs: (n: number) => string;
    newPath: string;
    placeholder: string;
    exists: (runs: number) => string;
    missing: string;
    confirm: string;
    apply: string;
    recent: string;
    use: string;
    gone: string;
    locked: string;
    working: Record<AssistKind, string>;
    workingTitle: string;
    keepNote: string;
    fellBack: (path: string) => string;
    saved: string;
    problem: (p: WorkFolderProblem) => string;
  };
  curves: {
    loss: string;
    evalLoss: string;
    lr: string;
    gradNorm: string;
    step: string;
    compare: string;
    smoothing: string;
    noPoints: string;
    noGradNorm: string;
    rawHint: string;
    thinned: string;
    truncated: string;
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
}

const gb = (mib: number) => (mib / 1024).toFixed(mib >= 10 * 1024 ? 0 : 1);
export { gb };

const en: Strings = {
  lang: "en",
  app: { loading: "Loading", loadFailed: "The workbench could not be loaded", retry: "Try again" },
  nav: { launch: "New run", tasks: "Tasks" },
  status: { queued: "Queued", running: "Running", done: "Done", failed: "Failed", stopped: "Stopped" },
  launch: {
    heading: "What do you want to train?",
    sub: "Say what to train and on which data. The AI brings the data in and answers with a checklist of the run: change any value, then confirm to start.",
    promptLabel: "Tell the AI",
    promptPlaceholder: "For example: download an instruction dataset from Hugging Face into my datasets, then fine-tune Qwen3.5-0.8B on it with LoRA",
    followUpPlaceholder: "Tell the AI what to change",
    send: "Send",
    newChat: "New conversation",
    examples: [
      "LoRA fine-tune Qwen3.5-0.8B on the alpaca demo data",
      "Download a Chinese instruction dataset from Hugging Face into my datasets and set up SFT on it",
      "Turn the Q&A files in ~/data into a training set and set up a run",
    ],
    aiModel: "The model the AI uses",
    defaultModel: "Project default",
    retrainLine: (run) => `Retrain ${run}`,
  },
  card: {
    title: "Run checklist",
    rows: {
      model: "Model",
      dataset: "Dataset",
      method: "Method",
      learningRate: "Learning rate",
      length: "Length",
      loraRank: "LoRA rank · alpha",
      batch: "Batch × accumulation",
      gpu: "GPU",
      name: "Run name",
      estimate: "Estimated time",
    },
    epochs: (n) => (n === "1" ? "1 epoch" : `${n} epochs`),
    steps: (n) => `${n} steps`,
    rowCount: (n) => `${n.toLocaleString("en-US")} rows`,
    pickDataset: "Choose a dataset",
    pickGpu: "Choose a GPU",
    changeDataset: "Change the dataset",
    noGpus: "No GPU found",
    badNumber: "Enter a number above 0.",
    badWhole: "Enter a whole number above 0.",
    advanced: "Advanced: the full YAML",
    advancedHint:
      "The rows and this YAML are one config, and the YAML is what is saved. The workbench sets output_dir; dataset_dir <datasets> is your datasets folder, <builtin> LlamaFactory's demo data.",
    confirm: "Confirm and start training",
    confirming: "Starting",
    keepChanging: "Keep changing",
    confirmHint: "Training starts as soon as you confirm. To change it afterwards, retrain it from its task.",
    problems: "Fix these before starting:",
    older: "An earlier checklist",
    started: (run) => `Started training ${run}`,
    changed: (now, was) => `You changed this to ${now} (AI suggested ${was})`,
    rankAlpha: (rank, alpha) => (alpha === "" ? rank : `${rank} · alpha ${alpha}`),
    rateHint: {
      lora_low: "Low for LoRA, which usually trains between 5e-5 and 5e-4, around 1e-4.",
      lora_high: "High for LoRA, which usually trains between 5e-5 and 5e-4, around 1e-4.",
      full_low: "Low for a full fine-tune, which usually trains between 5e-6 and 5e-5, around 1e-5.",
      full_high: "High for a full fine-tune, which usually trains between 5e-6 and 5e-5, around 1e-5.",
    },
    estimateNote: "The AI's rough estimate. The task shows the real time.",
    estimateNoteDownload: "The AI's rough estimate, plus the first download of the model. The task shows the real time.",
  },
  field: {
    dataset: "Dataset",
    datasetBuiltin: "LlamaFactory demos",
    datasetMine: "My datasets",
    datasetRows: (rows, format) => [rows === null ? null : `${rows.toLocaleString("en-US")} rows`, format === null ? null : en.formats[format]].filter(Boolean).join(" · "),
    datasetStages: (stages) => `Suits ${stages.map((x) => x.toUpperCase()).join(" / ")}.`,
    datasetFolder: (path) => `In ${path}`,
    datasetEmpty: "No datasets of your own yet. Ask the AI to bring one in, or upload a file.",
    datasetUnregistered: "Not registered yet: registered when a run first uses it",
    upload: "Upload .json / .jsonl",
    uploading: "Uploading",
    uploaded: (name, rows) => `Added ${name}: ${rows.toLocaleString("en-US")} rows.`,
    stages: { sft: "SFT", dpo: "DPO", pt: "Pre-train" },
    methods: { lora: "LoRA", full: "Full" },
    epochs: "Epochs",
    steps: "Max steps",
    batch: "Batch size per GPU",
    accumulation: "Gradient accumulation",
    loraRank: "LoRA rank",
    loraAlpha: "LoRA alpha",
    gpus: "GPUs",
    gpuMemory: (used, total) => `${used} / ${total} GB`,
    gpuHeldBy: (run) => `used by ${run}`,
    gpuInUse: "in use",
    stepUp: "Increase",
    stepDown: "Decrease",
  },
  compare: { add: "Compare", search: "Find a run", remove: (run) => `Remove ${run}`, none: "No other runs with curves" },
  formats: { alpaca: "Alpaca", sharegpt: "ShareGPT", openai: "OpenAI messages", preference: "Preference pairs", text: "Plain text" },
  uploadError: (code, limitMb) =>
    ({
      too_large: `The file is over ${limitMb} MB, too big to upload here. Ask the Agent to put it in the workbench's datasets folder.`,
      bad_name: "Upload a .json or .jsonl file.",
      not_json: "The file is not JSON: a JSON array of objects, or one object per line (.jsonl).",
      empty: "The file has no rows.",
      unknown_format: "The rows are not a format LlamaFactory reads: alpaca (instruction / output), ShareGPT (conversations), OpenAI (messages), preference pairs (chosen / rejected) or text.",
    })[code],
  problem: (p) => {
    const at = p.line !== undefined ? `Line ${p.line}: ` : "";
    switch (p.code) {
      case "syntax":
        return `${at}not a \`key: value\` line.`;
      case "nested":
        return `${at}only flat \`key: value\` lines are supported here; ask the Agent for configs with lists or nested settings.`;
      case "duplicate":
        return `${at}${p.key} is set twice.`;
      case "anchor":
        return `${at}anchors, aliases and tags are not supported.`;
      case "escape":
        return `${at}use single quotes instead of backslash escapes.`;
      case "multi_doc":
        return `${at}one YAML document only.`;
      case "too_large":
        return "The YAML is too long.";
      case "missing":
        return `${p.key} is missing.`;
      case "nothing_to_do":
        return "Set do_train: true.";
      case "path_value":
        return `${at}${p.key} may not name a path outside the run.`;
      case "model_id":
        return `${at}the model must be a Hugging Face id such as Qwen/Qwen3.5-0.8B.`;
      case "dataset_dir":
        return `${at}dataset_dir must be <datasets> (your datasets) or <builtin> (LlamaFactory's demos).`;
      case "builtin_needs_docker":
        return "LlamaFactory's demo datasets come with its Docker image, and runs here do not start in Docker. Use one of your own datasets instead.";
      case "unknown_dataset":
        return `${p.value} is not in your datasets.`;
      case "bad_run_name":
        return "The run name may hold letters, digits, . _ and - only.";
      case "run_exists":
        return `A run named ${p.value} already exists.`;
      case "no_gpu":
        return "Pick at least one GPU.";
      case "unknown_gpu":
        return `GPU ${p.value} is not on this computer.`;
      case "not_ready":
        return "This computer cannot start runs yet.";
    }
  },
  env: {
    checking: "Checking this computer",
    summary: (gpus, runner) => `${gpus} · ${runner}`,
    cli: "llamafactory-cli",
    docker: (image) => `Docker, ${image}`,
    missing: {
      no_gpu: "No NVIDIA GPU or mapped Ascend NPU was found on this computer.",
      no_runner: "No compatible runner is available (Ascend NPU requires local llamafactory-cli).",
      no_image: "Docker has no LlamaFactory image that runs on these GPUs.",
      checking_image: "Checking the LlamaFactory images",
    },
    prepare: "Let AI prepare it",
    hubDown: "The model hub is not answering: a model not downloaded yet may fail to load.",
    gpusLine: (count, name) => (count === 1 ? name : `${count} × ${name}`),
  },
  tasks: {
    name: "Run",
    model: "Model",
    method: "Method",
    status: "Status",
    progress: "Progress",
    loss: "Loss",
    started: "Started",
    actions: "Actions",
    emptyTitle: "No training yet",
    emptyBody: "Start a run from the launch page, or ask the Agent to train one: every run appears here.",
    newRun: "New run",
    dataset: "Dataset",
    count: (n) => (n === 1 ? "1 run" : `${n} runs`),
    starting: "Starting",
    left: (time) => `${time} left`,
    waitingFor: (gpus) => `Waiting for GPU ${gpus}`,
    byAgent: "Started by the Agent",
    open: (run) => `Open ${run}`,
  },
  actions: {
    stop: "Stop",
    retrain: "Retrain",
    delete: "Delete",
    cancel: "Cancel",
    stopTitle: (run) => `Stop ${run}?`,
    stopBody: "The run ends now. What it has written so far stays, and you can retrain it later.",
    deleteTitle: (run) => `Delete ${run}?`,
    deleteBody: "Its folder goes for good: the config, the log, the curves and any trained weights.",
    failed: (message) => `That did not work: ${message}`,
  },
  detail: {
    back: "All tasks",
    tabs: { curves: "Curves", config: "Config", results: "Results", log: "Log" },
    gone: "This run is no longer in the runs folder.",
    gpus: (gpus) => `GPU ${gpus}`,
  },
  failure: {
    kinds: {
      oom: "The GPU ran out of memory. Lower the batch size or the cutoff length, use LoRA, or pick a GPU with more free memory.",
      no_kernel: "The image's torch is too old for this GPU. Use the CUDA 12.8 image.",
      torch_version: "LlamaFactory refused this torch version for the model. Use an image with torch 2.10.",
      uid: "The container had no user name for its user id.",
      template: "LlamaFactory does not know this template. Use the model family's template.",
      dataset: "LlamaFactory could not read the dataset: its name, file or columns do not match.",
      no_samples: "No usable rows: the columns or the format do not match the data, or the cutoff length is too short.",
      hub: "The model could not be downloaded: the model hub did not answer.",
      output_exists: "The output folder was not empty.",
      docker: "Docker could not start the run.",
      killed: "The run was killed, often because the computer ran out of memory.",
      other: "LlamaFactory stopped with an error.",
    },
    oomLora:
      "The GPU ran out of memory. Lower the LoRA rank, set the batch size to 1 and raise the gradient accumulation to keep the effective batch, shorten the cutoff length, or pick a GPU with more free memory.",
    askAi: "Let AI look at it",
    noDraft: "The AI did not change the config.",
    fixReady: "The AI prepared a fixed config.",
  },
  assist: {
    configuring: "AI is configuring the run",
    analyzing: "AI is reading the failure",
    preparing: "AI is preparing this computer",
    stop: "Stop",
    noSummary: "Here is the run to check.",
    noAnswer: "The AI wrote no answer.",
    reanalyze: "Analyze again",
    failed: (error) => `The AI could not finish: ${error}`,
    thinking: "Thinking",
    tools: { command: "Running a command", read: "Reading a file", write: "Writing a file", search: "Searching", other: "Using a tool" },
    busy: "The AI is still answering your last message.",
    you: "You",
    ai: "AI",
    minutes: (n) => `${n} min`,
  },
  approval: {
    title: "The AI needs your approval to run this command",
    why: "This project asks before commands like this one run. Nothing continues until you choose.",
    allow: "Allow",
    deny: "Deny",
    waiting: "Waiting for your approval",
  },
  rsi: {
    button: "RSI self-evolution",
    confirmTitle: (run) => `Let the AI improve ${run} by itself?`,
    confirmBody: [
      "The AI reads this run's curves, forms a hypothesis about its learning rate and trains a new run to test it.",
      "From that run's results it decides the second learning rate and trains once more: 2 rounds, one after the other.",
      "Only the learning rate changes. Both runs start without asking you again, each about as long as this one.",
      "You can follow every step here and stop it at any time.",
    ],
    confirm: "Start",
    busy: "Another RSI is working: stop it or wait for it first.",
    title: "RSI self-evolution · learning rate",
    rounds: (started, max) => `Round ${Math.max(started, 1)} of ${max}`,
    stopped: "Stopped",
    ended: "Ended early",
    finished: "Finished",
    stop: "Stop",
    working: "AI is evolving the run",
    waiting: "AI is waiting for the round to finish",
    baseline: "Baseline",
    round: (n) => `Round ${n}`,
    lr: (value) => `lr ${value}`,
    missing: "deleted",
    bestEval: "Best eval loss",
    best: "Best",
    bestHint: "The lowest best eval loss of these runs",
    hypothesis: "Hypothesis",
    decision: "Decision",
    afterRound: (n) => `After round ${n}'s results`,
    deciding: (round) => (round === 1 ? "The AI is reading the baseline's curves" : `The AI is deciding from round ${round - 1}'s results`),
    noConclusion: "The AI ended without a summary.",
    compare: (n) => `Compare the ${n} curves`,
  },
  settings: {
    open: "Work folder",
    title: "Work folder",
    intro: "Runs, datasets and the AI's drafts all live in this folder, in runs/, datasets/ and drafts/.",
    current: "In use",
    isDefault: "Default",
    runs: (n) => (n === 1 ? "1 run" : `${n} runs`),
    newPath: "Another folder",
    placeholder: "For example ~/llamafactory or /data/llamafactory",
    exists: (runs) => (runs > 0 ? `Exists, with ${runs === 1 ? "1 run" : `${runs} runs`}.` : "Exists."),
    missing: "Does not exist yet: it is created when you use it.",
    confirm: "Use this folder outside my home folder",
    apply: "Use this folder",
    recent: "Used before",
    use: "Switch",
    gone: "No longer there",
    locked: "A run is queued or running, or the AI is working: the folder can change once they end.",
    working: { configure: "AI is configuring a run", diagnose: "AI is reading a failure", prepare: "AI is preparing this computer", rsi: "RSI self-evolution" },
    workingTitle: "AI tasks working now",
    keepNote: "Changing folders moves nothing: runs stay in their folder and show again when you switch back.",
    fellBack: (path) => `The work folder ${path} is no longer usable; the default folder is in use for now.`,
    saved: "The work folder changed.",
    problem: (p) => {
      switch (p.code) {
        case "not_absolute":
          return "Enter a full path, starting with / or ~.";
        case "dot_segments":
          return "The path may not contain . or .. segments.";
        case "link":
          return `The path goes through a link. Use the real folder instead: ${p.value ?? ""}`;
        case "not_dir":
          return `${p.value ?? "Part of the path"} is not a folder.`;
        case "system":
          return "A system folder cannot be the work folder.";
        case "nested":
          return "It cannot be inside the workbench's own runs, datasets or drafts folder.";
        case "unwritable":
          return `${p.value ?? "The folder"} cannot be created or written.`;
        case "confirm_needed":
          return "This folder is outside your home folder: confirm it first.";
        case "busy":
          return "A run is queued or running, or the AI is working: the folder can change once they end.";
      }
    },
  },
  curves: {
    loss: "Training loss",
    evalLoss: "Eval loss",
    lr: "Learning rate",
    gradNorm: "Gradient norm",
    step: "Step",
    compare: "Compare",
    smoothing: "Smoothing",
    noPoints: "No points yet",
    noGradNorm: "No gradient norm logged yet",
    rawHint: "Faint lines are the raw values.",
    thinned: "Long runs are thinned to 2,000 points per curve.",
    truncated: "The trainer log is longer than the workbench reads: these are its newest steps.",
  },
  config: {
    missing: "This run has no config.yaml",
    missingHint: "A run started outside the workbench shows its YAML here once it is saved as config.yaml in its folder.",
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
    missingHint: "A run started outside the workbench shows its log here when its output goes to running_log.txt in its folder.",
    truncated: "The end of the log",
    empty: "The log is empty so far.",
  },
};

const zh: Strings = {
  lang: "zh",
  app: { loading: "正在加载", loadFailed: "无法加载工作台", retry: "重试" },
  nav: { launch: "新建训练", tasks: "任务" },
  status: { queued: "排队中", running: "运行中", done: "已完成", failed: "失败", stopped: "已停止" },
  launch: {
    heading: "想训练什么模型？",
    sub: "说清楚想训练什么、用什么数据。AI 会把数据准备好，并回复一份训练配置清单：可以直接改其中任意一项，确认后开始训练。",
    promptLabel: "告诉 AI",
    promptPlaceholder: "例如：从 Hugging Face 下载一个指令数据集放进我的数据集，再用 LoRA 微调 Qwen3.5-0.8B",
    followUpPlaceholder: "继续告诉 AI 要改什么",
    send: "发送",
    newChat: "新对话",
    examples: [
      "用 alpaca 示例数据给 Qwen3.5-0.8B 做 LoRA 微调",
      "从 Hugging Face 下载一个中文指令数据集放进我的数据集，再配置 SFT",
      "把 ~/data 里的问答文件整理成训练集，并配置一次训练",
    ],
    aiModel: "AI 使用的模型",
    defaultModel: "项目默认模型",
    retrainLine: (run) => `重新训练 ${run}`,
  },
  card: {
    title: "训练配置清单",
    rows: {
      model: "模型",
      dataset: "数据集",
      method: "方法",
      learningRate: "学习率",
      length: "训练长度",
      loraRank: "LoRA 秩 · alpha",
      batch: "批大小 × 梯度累积",
      gpu: "GPU",
      name: "训练名称",
      estimate: "预计用时",
    },
    epochs: (n) => `${n} 个 epoch`,
    steps: (n) => `${n} 步`,
    rowCount: (n) => `${n.toLocaleString("zh-CN")} 条`,
    pickDataset: "选择数据集",
    pickGpu: "选择 GPU",
    changeDataset: "修改数据集",
    noGpus: "没有找到 GPU",
    badNumber: "请输入大于 0 的数。",
    badWhole: "请输入大于 0 的整数。",
    advanced: "高级：完整 YAML",
    advancedHint: "清单和这段 YAML 是同一份配置，保存的是 YAML。output_dir 由工作台设置；dataset_dir 为 <datasets> 表示你的数据集目录，<builtin> 表示 LlamaFactory 自带的示例数据。",
    confirm: "确认并开始训练",
    confirming: "正在启动",
    keepChanging: "继续修改",
    confirmHint: "确认后立即开始训练；之后要改，请在任务里重新训练。",
    problems: "开始前请先处理：",
    older: "较早的配置清单",
    started: (run) => `已开始训练 ${run}`,
    changed: (now, was) => `你改为 ${now}（AI 原建议 ${was}）`,
    rankAlpha: (rank, alpha) => (alpha === "" ? rank : `${rank} · alpha ${alpha}`),
    rateHint: {
      lora_low: "对 LoRA 偏低，LoRA 通常在 5e-5 到 5e-4 之间，常用 1e-4。",
      lora_high: "对 LoRA 偏高，LoRA 通常在 5e-5 到 5e-4 之间，常用 1e-4。",
      full_low: "对全参微调偏低，全参微调通常在 5e-6 到 5e-5 之间，常用 1e-5。",
      full_high: "对全参微调偏高，全参微调通常在 5e-6 到 5e-5 之间，常用 1e-5。",
    },
    estimateNote: "AI 的粗略估计，实际用时以任务页为准。",
    estimateNoteDownload: "AI 的粗略估计，另需首次下载模型；实际用时以任务页为准。",
  },
  field: {
    dataset: "数据集",
    datasetBuiltin: "LlamaFactory 示例数据",
    datasetMine: "我的数据集",
    datasetRows: (rows, format) => [rows === null ? null : `${rows.toLocaleString("zh-CN")} 条`, format === null ? null : zh.formats[format]].filter(Boolean).join(" · "),
    datasetStages: (stages) => `适用于 ${stages.map((x) => x.toUpperCase()).join(" / ")}。`,
    datasetFolder: (path) => `位于 ${path}`,
    datasetEmpty: "还没有你自己的数据集。可以让 AI 把数据放进来，也可以上传文件。",
    datasetUnregistered: "尚未登记：第一次用它训练时自动登记",
    upload: "上传 .json / .jsonl",
    uploading: "正在上传",
    uploaded: (name, rows) => `已添加 ${name}：${rows.toLocaleString("zh-CN")} 条。`,
    stages: { sft: "SFT", dpo: "DPO", pt: "预训练" },
    methods: { lora: "LoRA", full: "全参数" },
    epochs: "轮数",
    steps: "最大步数",
    batch: "每卡批大小",
    accumulation: "梯度累积",
    loraRank: "LoRA 秩",
    loraAlpha: "LoRA alpha",
    gpus: "GPU",
    gpuMemory: (used, total) => `${used} / ${total} GB`,
    gpuHeldBy: (run) => `${run} 正在使用`,
    gpuInUse: "被占用",
    stepUp: "增加",
    stepDown: "减少",
  },
  compare: { add: "对比", search: "搜索训练", remove: (run) => `移除 ${run}`, none: "没有其他带曲线的训练" },
  formats: { alpaca: "Alpaca", sharegpt: "ShareGPT", openai: "OpenAI 消息", preference: "偏好对", text: "纯文本" },
  uploadError: (code, limitMb) =>
    ({
      too_large: `文件超过 ${limitMb} MB，无法在这里上传。请让 Agent 把它放进工作台的数据集目录。`,
      bad_name: "请上传 .json 或 .jsonl 文件。",
      not_json: "文件不是 JSON：应为对象组成的 JSON 数组，或每行一个对象（.jsonl）。",
      empty: "文件里没有数据。",
      unknown_format: "数据格式不是 LlamaFactory 能读取的格式：alpaca（instruction / output）、ShareGPT（conversations）、OpenAI（messages）、偏好对（chosen / rejected）或纯文本。",
    })[code],
  problem: (p) => {
    const at = p.line !== undefined ? `第 ${p.line} 行：` : "";
    switch (p.code) {
      case "syntax":
        return `${at}不是 \`key: value\` 格式。`;
      case "nested":
        return `${at}这里只支持扁平的 \`key: value\`；带列表或嵌套设置的配置请交给 Agent。`;
      case "duplicate":
        return `${at}${p.key} 重复设置。`;
      case "anchor":
        return `${at}不支持锚点、别名和标签。`;
      case "escape":
        return `${at}请用单引号代替反斜杠转义。`;
      case "multi_doc":
        return `${at}只能有一个 YAML 文档。`;
      case "too_large":
        return "YAML 太长。";
      case "missing":
        return `缺少 ${p.key}。`;
      case "nothing_to_do":
        return "请设置 do_train: true。";
      case "path_value":
        return `${at}${p.key} 不能指向训练目录之外的路径。`;
      case "model_id":
        return `${at}模型必须是 Hugging Face ID，例如 Qwen/Qwen3.5-0.8B。`;
      case "dataset_dir":
        return `${at}dataset_dir 只能是 <datasets>（你的数据集）或 <builtin>（LlamaFactory 示例数据）。`;
      case "builtin_needs_docker":
        return "LlamaFactory 示例数据随 Docker 镜像提供，而这里的训练不在 Docker 中运行。请改用你自己的数据集。";
      case "unknown_dataset":
        return `你的数据集里没有 ${p.value}。`;
      case "bad_run_name":
        return "训练名称只能包含字母、数字、. _ 和 -。";
      case "run_exists":
        return `已有名为 ${p.value} 的训练。`;
      case "no_gpu":
        return "请至少选择一块 GPU。";
      case "unknown_gpu":
        return `这台机器上没有 GPU ${p.value}。`;
      case "not_ready":
        return "这台机器暂时还不能启动训练。";
    }
  },
  env: {
    checking: "正在检查这台机器",
    summary: (gpus, runner) => `${gpus} · ${runner}`,
    cli: "llamafactory-cli",
    docker: (image) => `Docker，${image}`,
    missing: {
      no_gpu: "这台机器上没有找到 NVIDIA GPU 或已映射的昇腾 NPU。",
      no_runner: "这里没有可用的训练运行器（昇腾 NPU 需要本地 llamafactory-cli）。",
      no_image: "Docker 里没有能在这些 GPU 上运行的 LlamaFactory 镜像。",
      checking_image: "正在检查 LlamaFactory 镜像",
    },
    prepare: "让 AI 准备环境",
    hubDown: "模型仓库暂时无法访问：尚未下载的模型可能加载失败。",
    gpusLine: (count, name) => (count === 1 ? name : `${count} × ${name}`),
  },
  tasks: {
    name: "训练",
    model: "模型",
    method: "方法",
    status: "状态",
    progress: "进度",
    loss: "损失",
    started: "开始时间",
    actions: "操作",
    emptyTitle: "还没有训练任务",
    emptyBody: "在新建训练页启动一次训练，或让 Agent 来训练：所有训练都会出现在这里。",
    newRun: "新建训练",
    dataset: "数据集",
    count: (n) => `${n} 个训练`,
    starting: "正在启动",
    left: (time) => `剩余 ${time}`,
    waitingFor: (gpus) => `等待 GPU ${gpus}`,
    byAgent: "由 Agent 启动",
    open: (run) => `打开 ${run}`,
  },
  actions: {
    stop: "停止",
    retrain: "重新训练",
    delete: "删除",
    cancel: "取消",
    stopTitle: (run) => `停止 ${run}？`,
    stopBody: "训练会立即结束。已经写出的内容会保留，之后仍可重新训练。",
    deleteTitle: (run) => `删除 ${run}？`,
    deleteBody: "它的目录会被彻底删除：配置、日志、曲线和训练出的权重。",
    failed: (message) => `操作失败：${message}`,
  },
  detail: {
    back: "全部任务",
    tabs: { curves: "曲线", config: "配置", results: "结果", log: "日志" },
    gone: "这次训练已不在训练目录中。",
    gpus: (gpus) => `GPU ${gpus}`,
  },
  failure: {
    kinds: {
      oom: "GPU 显存不足。请调小批大小或截断长度、改用 LoRA，或换一块空闲显存更多的 GPU。",
      no_kernel: "镜像里的 torch 版本太旧，不支持这块 GPU。请使用 CUDA 12.8 镜像。",
      torch_version: "LlamaFactory 不支持这个 torch 版本运行该模型。请使用 torch 2.10 的镜像。",
      uid: "容器里没有对应用户 ID 的用户名。",
      template: "LlamaFactory 不认识这个模板。请使用该模型系列对应的模板。",
      dataset: "LlamaFactory 无法读取数据集：名称、文件或字段对不上。",
      no_samples: "没有可用的数据：字段或格式与数据不符，或者截断长度太短。",
      hub: "模型下载失败：模型仓库没有响应。",
      output_exists: "输出目录不是空的。",
      docker: "Docker 无法启动这次训练。",
      killed: "训练进程被终止，通常是机器内存不足。",
      other: "LlamaFactory 运行出错后停止。",
    },
    oomLora: "GPU 显存不足。请调低 LoRA 秩、把批大小设为 1 并调高梯度累积以保持等效批大小、缩短截断长度，或换一块空闲显存更多的 GPU。",
    askAi: "让 AI 看看",
    noDraft: "AI 没有修改配置。",
    fixReady: "AI 已给出修正后的配置。",
  },
  assist: {
    configuring: "AI 正在配置",
    analyzing: "AI 正在分析",
    preparing: "AI 正在准备环境",
    stop: "停止",
    noSummary: "请检查下面的训练配置。",
    noAnswer: "AI 没有写下回复。",
    reanalyze: "重新分析",
    failed: (error) => `AI 没能完成：${error}`,
    thinking: "思考中",
    tools: { command: "正在运行命令", read: "正在读取文件", write: "正在写入文件", search: "正在搜索", other: "正在使用工具" },
    busy: "AI 还在回答上一条消息。",
    you: "你",
    ai: "AI",
    minutes: (n) => `${n} 分钟`,
  },
  approval: {
    title: "AI 需要你批准才能运行这条命令",
    why: "这个项目要求这类命令运行前先经过确认。你选择之前，AI 会一直等待。",
    allow: "允许",
    deny: "拒绝",
    waiting: "等待你批准",
  },
  rsi: {
    button: "RSI 自进化",
    confirmTitle: (run) => `让 AI 自己改进 ${run}？`,
    confirmBody: [
      "AI 先读这次训练的曲线，对学习率提出一个假设，再训练一次来验证。",
      "然后根据这一轮的结果决定第二个学习率，再训练一次：共 2 轮，一轮接一轮。",
      "只改学习率。两次训练都不会再询问你，每次耗时和这次差不多。",
      "每一步都会显示在这里，随时可以停止。",
    ],
    confirm: "开始",
    busy: "另一个 RSI 自进化正在进行，请先停止它或等它结束。",
    title: "RSI 自进化 · 学习率",
    rounds: (started, max) => `第 ${Math.max(started, 1)} / ${max} 轮`,
    stopped: "已停止",
    ended: "提前结束",
    finished: "已完成",
    stop: "停止",
    working: "AI 正在自进化",
    waiting: "AI 正在等这一轮训练完成",
    baseline: "基线",
    round: (n) => `第 ${n} 轮`,
    lr: (value) => `学习率 ${value}`,
    missing: "已删除",
    bestEval: "最佳验证损失",
    best: "最优",
    bestHint: "这几次训练里最佳验证损失最低的一次",
    hypothesis: "假设",
    decision: "决策",
    afterRound: (n) => `等第 ${n} 轮的结果`,
    deciding: (round) => (round === 1 ? "AI 正在读基线的曲线" : `AI 正在根据第 ${round - 1} 轮的结果做决定`),
    noConclusion: "AI 没有写总结就结束了。",
    compare: (n) => `对比这 ${n} 条曲线`,
  },
  settings: {
    open: "工作目录",
    title: "工作目录",
    intro: "训练记录、数据集和 AI 写的草稿都放在这个文件夹里，分别在 runs/、datasets/ 和 drafts/ 下。",
    current: "当前目录",
    isDefault: "默认",
    runs: (n) => `${n} 次训练`,
    newPath: "换一个目录",
    placeholder: "例如 ~/llamafactory 或 /data/llamafactory",
    exists: (runs) => (runs > 0 ? `已存在，里面有 ${runs} 次训练。` : "已存在。"),
    missing: "还不存在，使用时会自动创建。",
    confirm: "确认使用这个主目录之外的文件夹",
    apply: "使用这个目录",
    recent: "用过的目录",
    use: "切换",
    gone: "已不存在",
    locked: "有训练在排队或运行，或 AI 正在工作，结束后才能更换目录。",
    working: { configure: "AI 正在配置训练", diagnose: "AI 正在分析失败原因", prepare: "AI 正在准备环境", rsi: "RSI 自进化" },
    workingTitle: "正在进行的 AI 任务",
    keepNote: "更换目录不会移动任何文件：训练留在原来的目录里，切换回去就能再看到。",
    fellBack: (path) => `工作目录 ${path} 已不可用，暂时改用默认目录。`,
    saved: "已更换工作目录。",
    problem: (p) => {
      switch (p.code) {
        case "not_absolute":
          return "请输入完整路径，以 / 或 ~ 开头。";
        case "dot_segments":
          return "路径里不能有 . 或 ..。";
        case "link":
          return `这个路径经过了链接，请直接使用真实的文件夹：${p.value ?? ""}`;
        case "not_dir":
          return `${p.value ?? "路径中的一段"} 不是文件夹。`;
        case "system":
          return "不能把系统目录用作工作目录。";
        case "nested":
          return "不能放在工作台自己的 runs、datasets 或 drafts 目录里。";
        case "unwritable":
          return `无法创建或写入 ${p.value ?? "这个文件夹"}。`;
        case "confirm_needed":
          return "这个目录在你的主目录之外，请先确认。";
        case "busy":
          return "有训练在排队或运行，或 AI 正在工作，结束后才能更换目录。";
      }
    },
  },
  curves: {
    loss: "训练损失",
    evalLoss: "验证损失",
    lr: "学习率",
    gradNorm: "梯度范数",
    step: "步数",
    compare: "对比",
    smoothing: "平滑",
    noPoints: "暂无数据",
    noGradNorm: "暂无梯度范数记录",
    rawHint: "浅色线为原始值。",
    thinned: "较长的训练每条曲线最多显示 2,000 个点。",
    truncated: "训练日志超出工作台读取的长度，这里显示的是最新的步数。",
  },
  config: {
    missing: "这次训练没有 config.yaml",
    missingHint: "在工作台之外启动的训练，把配置以 config.yaml 保存在训练目录里后会显示在这里。",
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
    missingHint: "在工作台之外启动的训练，把输出重定向到训练目录下的 running_log.txt 后会显示在这里。",
    truncated: "日志末尾",
    empty: "日志暂时为空。",
  },
};

export const DICTIONARIES: Record<"zh" | "en", Strings> = { zh, en };
