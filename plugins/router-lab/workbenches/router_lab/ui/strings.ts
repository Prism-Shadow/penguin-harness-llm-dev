/**
 * Every word the page shows, in both languages. `Strings` is the shape: a key added to one
 * dictionary and not the other is a type error.
 */
import type { JobKind, JobStatus } from "./types.js";

/**
 * What the copy calls the two tiers: their names, or their efforts when both are one model.
 * `Cheap` and `Strong` are the forms that open an English sentence: an effort capitalized, a
 * model name (hy4-flash) as it is.
 */
export interface TierNames {
  cheap: string;
  strong: string;
  Cheap: string;
  Strong: string;
}

export interface Strings {
  lang: "zh" | "en";
  app: { title: string; settings: string; loading: string; loadFailed: string; retry: string };
  tabs: { data: string; train: string; evaluate: string; deploy: string };
  top: { run: string; noRun: string; model: string; modelPath: string; method: string; checkpoint: string; noCheckpoint: string; gpuFree: (gpu: number) => string; gpuBusy: (gpu: number, kind: string) => string };
  methods: { full: string; lora: string };
  status: Record<JobStatus, string>;
  kinds: Record<JobKind, string>;
  job: { elapsed: string; spent: string; abort: string; log: string; noLog: string; progress: string; next: string; showLog: string; hideLog: string };
  data: {
    sourceTitle: string;
    bundled: string;
    bundledDesc: string;
    build: string;
    buildDesc: (t: TierNames) => string;
    useBundled: string;
    bundledMissing: string;
    runId: string;
    size: string;
    seed: string;
    mix: string;
    mixHint: string;
    budget: string;
    createRun: string;
    stepsTitle: string;
    collect: string;
    pilot: string;
    full: string;
    label: string;
    stepIdle: string;
    statsTitle: string;
    statsEmpty: string;
    train: string;
    val: string;
    test: string;
    excluded: string;
    unanswered: (n: string) => string;
    spend: string;
    spendOf: (budget: string) => string;
    gateOk: string;
    gateFail: string;
    gateDetail: (t: TierNames, miss: string, always: string) => string;
    sourceTable: (t: TierNames) => { source: string; n: string; cheap: string; cheap3: string; strong: string; labels: string; spend: string };
    histogram: string;
    trainVal: string;
    bundledRun: string;
  };
  train: {
    paramsTitle: string;
    method: string;
    lr: string;
    epochs: string;
    batch: string;
    accum: string;
    cutoff: string;
    warmup: string;
    scheduler: string;
    name: string;
    namePlaceholder: string;
    advanced: string;
    loraRank: string;
    loraAlpha: string;
    loraDropout: string;
    weightDecay: string;
    gradNorm: string;
    loggingSteps: string;
    seed: string;
    evalOnVal: string;
    target: string;
    targets: { strings: string; count: string; binary: string };
    binaryCut: string;
    binaryCuts: { 1: string; 2: string };
    balance: string;
    balanceNone: string;
    balanceOversample: string;
    balanceRatio: string;
    template: string;
    preview: string;
    start: string;
    abort: string;
    output: string;
    loss: string;
    evalLoss: string;
    bestStep: (step: number) => string;
    bestCheckpoint: (step: number) => string;
    selectionTitle: string;
    selectionCol: { step: string; auc: string; loss: string; kept: string };
    kept: string;
    lossEmpty: string;
    step: string;
    log: string;
    checkpoints: string;
    checkpointsEmpty: string;
    col: { name: string; method: string; lr: string; epochs: string; loss: string; status: string; predicted: string; evaluated: string };
    yes: string;
    no: string;
    needRun: string;
    needDataset: string;
    previewTitle: string;
    close: string;
  };
  evaluate: {
    pickTitle: string;
    predict: string;
    evaluate: string;
    tune: string;
    fixed: string;
    threshold: string;
    needCheckpoint: string;
    needPredictions: string;
    metricsFor: string;
    noMetrics: string;
    savings: (t: TierNames) => string;
    savingsDetail: (pct: string) => string;
    routedAcc: string;
    routedAccDetail: (t: TierNames, strong: string, cheap: string) => string;
    strongShare: (t: TierNames) => string;
    auc: string;
    aucDetail: (t: TierNames) => string;
    curve: string;
    curveCaptionX: string;
    curveCaptionY: string;
    sweep: string;
    policies: (t: TierNames) => Record<"cheap" | "strong" | "routed" | "oracle" | "random", string>;
    /** The same, short enough to stand beside a mark on the curve. */
    curveLabels: (t: TierNames) => Record<"cheap" | "strong" | "routed" | "oracle" | "random", string>;
    policyTable: (t: TierNames) => { policy: string; accuracy: string; cost: string; strongShare: string };
    perSource: string;
    col: (t: TierNames) => { source: string; n: string; routed: string; strong: string; cheap: string; savings: string; share: string };
    thresholdUsed: (t: string) => string;
    testNote: string;
    valNote: string;
    maxDrop: (t: TierNames) => string;
    referenceMark: string;
    operatingTitle: string;
    operatingCol: { point: string; threshold: string; accuracy: string; savings: (t: TierNames) => string };
    operatingTuned: string;
    operatingReference: string;
    operatingNever: (t: TierNames) => string;
    histogram: string;
    histogramAxis: string;
    histogramRow: (label: string, n: number) => string;
    histogramBin: (label: string, from: string, to: string, count: number) => string;
    /** How the threshold was tuned: `drop` in points; `fallback` when no threshold stayed within it. */
    tunedNote: (t: TierNames, drop: string, fallback: boolean) => string;
    split: string;
    splitVal: string;
    splitTest: string;
  };
  deploy: {
    title: string;
    threshold: string;
    start: string;
    stop: string;
    tiers: string;
    tierPair: (cheap: string, strong: string) => string;
    notDeployed: (t: TierNames) => string;
    api: string;
    gateway: string;
    healthy: string;
    starting: string;
    url: string;
    snippets: string;
    copyCurl: string;
    copyPython: string;
    playground: string;
    question: string;
    questionPlaceholder: string;
    ask: string;
    asking: string;
    score: string;
    model: string;
    latency: string;
    cost: string;
    costIfStrong: (t: TierNames) => string;
    tier: string;
    reasoningTokens: string;
    tokensDetail: (prompt: string, completion: string) => string;
    answer: string;
    stats: string;
    requests: string;
    spend: string;
    ifStrong: (t: TierNames) => string;
    saved: string;
    liveBudget: string;
    liveBudgetOf: (spent: string, budget: string) => string;
    replay: string;
    replayN: string;
    replayStart: string;
    replayAcc: string;
    recordedStrong: (t: TierNames, acc: string) => string;
    replayFailed: (n: number) => string;
    replaySavings: string;
    needDeploy: string;
  };
  settings: {
    title: string;
    save: string;
    cancel: string;
    saved: string;
    reset: string;
    fields: Record<
      | "runRoot"
      | "image"
      | "imageDigest"
      | "trainGpu"
      | "serveGpu"
      | "baseModelPath"
      | "baseModelId"
      | "hfEndpoint"
      | "hfHome"
      | "downloadProxy"
      | "labelBudgetCny"
      | "liveBudgetCny"
      | "uvPath"
      | "packageDir"
      | "apiPort"
      | "gatewayPort",
      string
    >;
    tierFields: { name: string; model: string; reasoning_effort: string; baseUrl: string; keyFile: string; prices: string };
    tierTitles: { cheap: string; strong: string };
    preset: string;
    presetCustom: string;
    hints: { keyFile: string; hfHome: string; packageDir: string; uvPath: string; reasoning: string };
    groups: { storage: string; image: string; model: string; secrets: string; budgets: string; ports: string };
  };
  errors: { title: string; next: (next: string) => string };
  preflight: {
    title: string;
    build: string;
    imageBlackwell: string;
    imageMissing: string;
    checks: { docker: string; gpus: string; image: string; keyFile: string; uv: string; package: string };
  };
}

/** A reasoning mode as the Deploy tab names it. */
const EFFORT_ZH: Record<string, string> = { none: "不思考", minimal: "极低推理强度", low: "低推理强度", medium: "中推理强度", high: "高推理强度", default: "思考" };
const EFFORT_EN: Record<string, string> = { none: "no thinking", minimal: "minimal effort", low: "low effort", medium: "medium effort", high: "high effort", default: "thinking" };
/** The first letter up, for an effort that opens an English sentence. */
const cap = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

const zh: Strings = {
  lang: "zh",
  app: { title: "路由实验室", settings: "设置", loading: "加载中", loadFailed: "无法加载工作台", retry: "重试" },
  tabs: { data: "数据", train: "训练", evaluate: "评估", deploy: "部署与测试" },
  top: {
    run: "数据集",
    noRun: "还没有数据集",
    model: "模型",
    modelPath: "模型路径",
    method: "微调方法",
    checkpoint: "检查点",
    noCheckpoint: "还没有检查点",
    gpuFree: (gpu) => `GPU ${gpu} 空闲`,
    gpuBusy: (gpu, kind) => `GPU ${gpu}：${kind}`,
  },
  methods: { full: "全参数", lora: "LoRA" },
  status: { running: "运行中", succeeded: "已完成", failed: "失败", aborted: "已中止", lost: "已丢失" },
  kinds: {
    collect: "收集",
    answer: "作答",
    label: "标注",
    train: "训练",
    predict: "预测",
    evaluate: "评估",
    api: "路由模型服务",
    serve: "网关",
    replay: "实时回放",
    image: "构建镜像",
  },
  job: {
    elapsed: "用时",
    spent: "花费",
    abort: "中止",
    log: "日志",
    noLog: "暂无输出",
    progress: "进度",
    next: "下一步",
    showLog: "显示日志",
    hideLog: "隐藏日志",
  },
  data: {
    sourceTitle: "数据来源",
    bundled: "内置数据集 v1",
    bundledDesc: "随插件附带、已标注好的数据集，离线可用，不产生调用费用。",
    build: "构建新数据集",
    buildDesc: (t) => `从 SuperGPQA、MMLU-Pro、MATH-500、AIME 2025、Big-Math 与 WebInstruct 收集题目，每题由 ${t.cheap} 作答三次、${t.strong} 作答一次，再标注。`,
    useBundled: "使用内置数据集",
    bundledMissing: "这个插件包没有附带数据集。",
    runId: "数据集 ID",
    size: "候选题数量",
    seed: "随机种子",
    mix: "来源配比",
    mixHint: "JSON 对象，例如 {\"supergpqa\": 2, \"math500\": 1}；留空使用默认配比",
    budget: "标注预算（元）",
    createRun: "创建数据集",
    stepsTitle: "构建步骤",
    collect: "收集",
    pilot: "试点作答",
    full: "完整作答",
    label: "标注",
    stepIdle: "尚未运行",
    statsTitle: "数据统计",
    statsEmpty: "标注完成后，这里会显示各来源的统计。",
    train: "训练集",
    val: "验证集",
    test: "测试集",
    excluded: "排除",
    unanswered: (n) => `另有 ${n} 题尚未作答`,
    spend: "标注花费",
    spendOf: (budget) => `预算 ${budget}`,
    gateOk: "数据分布满足门槛",
    gateFail: "数据分布过于偏斜",
    gateDetail: (t, miss, always) => `${t.cheap} 至少错一次而 ${t.strong} 答对：${miss}（需 ≥ 25%）；${t.cheap} 三次全对：${always}（需 ≤ 65%）`,
    sourceTable: (t) => ({ source: "来源", n: "题数", cheap: `${t.cheap} 首次准确率`, cheap3: `${t.cheap} 三次全对`, strong: `${t.strong} 准确率`, labels: "标签分布 0 / .33 / .67 / 1", spend: "花费" }),
    histogram: "标签分布",
    trainVal: "训练 + 验证",
    bundledRun: "内置",
  },
  train: {
    paramsTitle: "训练参数",
    method: "微调方法",
    lr: "学习率",
    epochs: "训练轮数",
    batch: "批大小",
    accum: "梯度累积",
    cutoff: "截断长度",
    warmup: "预热比例",
    scheduler: "学习率调度",
    name: "输出名称",
    namePlaceholder: "留空自动命名",
    advanced: "高级设置",
    loraRank: "LoRA 秩",
    loraAlpha: "LoRA alpha",
    loraDropout: "LoRA dropout",
    weightDecay: "权重衰减",
    gradNorm: "最大梯度范数",
    loggingSteps: "日志间隔步数",
    seed: "随机种子",
    evalOnVal: "每轮在验证集上计算损失",
    target: "训练目标",
    targets: { strings: "难度字符串（0.00–1.00）", count: "答错次数（0–3）", binary: "是否答错（0/1）" },
    binaryCut: "算作答错",
    binaryCuts: { 1: "3 次中至少错 1 次", 2: "3 次中至少错 2 次" },
    balance: "标签平衡",
    balanceNone: "不平衡",
    balanceOversample: "过采样稀少标签",
    balanceRatio: "平衡比例",
    template: "对话模板",
    preview: "预览命令",
    start: "开始训练",
    abort: "中止",
    output: "输出",
    loss: "损失曲线",
    evalLoss: "验证损失",
    bestStep: (step) => `保留第 ${step} 步`,
    bestCheckpoint: (step) => `保留的检查点（第 ${step} 步，验证集 AUC 最高）`,
    selectionTitle: "各检查点的验证集 AUC（训练后打分）",
    selectionCol: { step: "步数", auc: "验证集 AUC", loss: "验证损失", kept: "" },
    kept: "保留",
    lossEmpty: "训练开始记录日志后显示损失曲线。",
    step: "步数",
    log: "训练日志",
    checkpoints: "检查点",
    checkpointsEmpty: "训练完成后，检查点会列在这里。",
    col: { name: "名称", method: "方法", lr: "学习率", epochs: "轮数", loss: "最终损失", status: "状态", predicted: "已预测", evaluated: "已评估" },
    yes: "是",
    no: "否",
    needRun: "先在「数据」页选择或创建一个数据集。",
    needDataset: "这个数据集还没有标注完成。",
    previewTitle: "预览命令",
    close: "关闭",
  },
  evaluate: {
    pickTitle: "预测与评估",
    predict: "在验证集与测试集上预测",
    evaluate: "评估",
    tune: "验证集调优",
    fixed: "固定值",
    threshold: "阈值",
    needCheckpoint: "先在顶部选择一个检查点。",
    needPredictions: "先运行预测。",
    metricsFor: "评估结果",
    noMetrics: "评估完成后，这里会显示节省的成本与准确率。",
    savings: (t) => `比始终用 ${t.strong} 节省`,
    savingsDetail: (p) => `节省其成本的 ${p}`,
    routedAcc: "路由准确率",
    routedAccDetail: (t, strong, cheap) => `始终 ${t.strong} ${strong} · 始终 ${t.cheap} ${cheap}`,
    strongShare: (t) => `${t.strong} 占比`,
    auc: "路由 AUC",
    aucDetail: (t) => `区分 ${t.cheap} 会答错的题目`,
    curve: "成本–准确率曲线",
    curveCaptionX: "测试集总成本（元）",
    curveCaptionY: "准确率",
    sweep: "阈值扫描",
    policies: (t) => ({ cheap: `始终 ${t.cheap}`, strong: `始终 ${t.strong}`, routed: "路由", oracle: "理想路由", random: "同占比随机" }),
    curveLabels: (t) => ({ cheap: t.cheap, strong: t.strong, routed: "路由", oracle: "理想", random: "随机" }),
    policyTable: (t) => ({ policy: "策略", accuracy: "准确率", cost: "成本", strongShare: `${t.strong} 占比` }),
    perSource: "按来源",
    col: (t) => ({ source: "来源", n: "题数", routed: "路由准确率", strong: `${t.strong} 准确率`, cheap: `${t.cheap} 准确率`, savings: "节省", share: `${t.strong} 占比` }),
    thresholdUsed: (t) => `阈值 ${t}`,
    testNote: "这些是测试集上的结果；阈值从不在测试集上挑选。",
    maxDrop: (t) => `比始终 ${t.strong} 最多低（百分点）`,
    referenceMark: "参考（测试集）",
    operatingTitle: "测试集上的工作点",
    operatingCol: { point: "工作点", threshold: "阈值", accuracy: "准确率", savings: (t) => `比始终 ${t.strong} 节省` },
    operatingTuned: "验证集调优的阈值（即结果）",
    operatingReference: "仅供参考：在测试集上选出",
    operatingNever: (t) => `测试集上没有阈值能达到始终 ${t.strong} 的准确率`,
    histogram: "各标签的难度分分布",
    histogramAxis: "难度分（虚线为阈值）",
    histogramRow: (label, n) => `标签 ${label} · ${n}`,
    histogramBin: (label, from, to, count) => `标签 ${label}，难度分 ${from}–${to}：${count} 题`,
    tunedNote: (t, d, fallback) =>
      fallback
        ? `验证集上没有阈值能让准确率比始终 ${t.strong} 低不超过 ${d} 个百分点，因此取准确率最高者。`
        : `阈值是验证集上准确率比始终 ${t.strong} 低不超过 ${d} 个百分点的最便宜者。`,
    valNote: "这些是验证集上的结果，用来调整阈值和训练配置。",
    split: "评估数据",
    splitVal: "验证集",
    splitTest: "测试集",
  },
  deploy: {
    title: "部署",
    threshold: "阈值",
    start: "部署",
    stop: "停止",
    tiers: "两档",
    tierPair: (cheap, strong) => `${cheap} / ${strong}`,
    notDeployed: (t) => `尚未部署。选择一个检查点后部署：路由模型运行在服务 GPU 上，网关在它前面把每个问题转发到 ${t.cheap} 或 ${t.strong}。`,
    api: "路由模型",
    gateway: "网关",
    healthy: "就绪",
    starting: "启动中",
    url: "网关地址",
    snippets: "调用示例",
    copyCurl: "复制 curl",
    copyPython: "复制 Python",
    playground: "试一试",
    question: "问题",
    questionPlaceholder: "输入一个问题，看路由器把它发往哪个模型",
    ask: "提问",
    asking: "等待回答",
    score: "难度分",
    model: "选中的模型",
    latency: "延迟",
    cost: "成本",
    costIfStrong: (t) => `若用 ${t.strong} 的成本`,
    tier: "选中的档位",
    reasoningTokens: "推理 token",
    tokensDetail: (prompt, completion) => `输入 ${prompt} · 输出 ${completion}`,
    answer: "回答",
    stats: "累计统计",
    requests: "请求数",
    spend: "实际花费",
    ifStrong: (t) => `始终用 ${t.strong} 的花费`,
    saved: "节省",
    liveBudget: "实时测试预算",
    liveBudgetOf: (spent, budget) => `${spent} / ${budget}`,
    replay: "回放测试题",
    replayN: "题目数量",
    replayStart: "开始回放",
    replayAcc: "准确率",
    recordedStrong: (t, acc) => `同一批题目记录的 ${t.strong} 准确率 ${acc}`,
    replayFailed: (n) => `${n} 题网关未答出，已跳过`,
    replaySavings: "节省",
    needDeploy: "部署后可用。",
  },
  settings: {
    title: "设置",
    save: "保存",
    cancel: "取消",
    saved: "已保存",
    reset: "恢复默认",
    fields: {
      runRoot: "数据集目录",
      image: "LlamaFactory 镜像",
      imageDigest: "镜像摘要",
      trainGpu: "训练 / 预测 GPU",
      serveGpu: "服务 GPU",
      baseModelPath: "基座模型路径",
      baseModelId: "基座模型 ID（路径不存在时下载）",
      hfEndpoint: "Hugging Face 地址",
      hfHome: "Hugging Face 缓存目录",
      downloadProxy: "下载代理",
      labelBudgetCny: "标注预算（元）",
      liveBudgetCny: "实时测试预算（元）",
      uvPath: "uv 路径",
      packageDir: "插件包目录",
      apiPort: "路由模型端口",
      gatewayPort: "网关端口",
    },
    tierFields: { name: "显示名称", model: "模型", reasoning_effort: "推理强度", baseUrl: "接口地址", keyFile: "密钥文件", prices: "价格（元 / 百万 token：未命中输入、命中输入、输出）" },
    tierTitles: { cheap: "便宜档", strong: "强档" },
    preset: "两档的预设",
    presetCustom: "自定义",
    hints: {
      keyFile: "只保存路径；密钥只由流水线读取，不会发往浏览器",
      hfHome: "留空使用工作台自己的缓存",
      packageDir: "留空自动从插件目录查找",
      uvPath: "留空从 PATH 查找",
      reasoning: "标注数据用的就是这两档；网关、试一试与回放发送同样的模型与推理强度",
    },
    groups: { storage: "存储", image: "镜像与 GPU", model: "基座模型", secrets: "下载", budgets: "预算", ports: "端口" },
  },
  errors: { title: "操作失败", next: (next) => `下一步：${next}` },
  preflight: {
    title: "运行环境还没准备好",
    build: "构建镜像",
    imageBlackwell: "这台机器的 GPU 是 Blackwell 架构（RTX 50 系列），官方 LlamaFactory 镜像早于它发布，其中的 torch 只支持到 sm_90。构建会在官方镜像上换装面向 CUDA 12.8 的 torch 2.10，约需 4 分钟。",
    imageMissing: "本机没有设置中的 LlamaFactory 镜像。可以从插件附带的 Dockerfile 构建，或在设置中换成已有的镜像。",
    checks: { docker: "Docker", gpus: "GPU", image: "镜像", keyFile: "密钥文件", uv: "uv", package: "插件包" },
  },
};

const en: Strings = {
  lang: "en",
  app: { title: "Router Lab", settings: "Settings", loading: "Loading", loadFailed: "The workbench could not be loaded", retry: "Try again" },
  tabs: { data: "Data", train: "Train", evaluate: "Evaluate", deploy: "Deploy & Test" },
  top: {
    run: "Dataset",
    noRun: "No dataset yet",
    model: "Model",
    modelPath: "Model path",
    method: "Finetuning method",
    checkpoint: "Checkpoint",
    noCheckpoint: "No checkpoint yet",
    gpuFree: (gpu) => `GPU ${gpu} free`,
    gpuBusy: (gpu, kind) => `GPU ${gpu}: ${kind}`,
  },
  methods: { full: "Full", lora: "LoRA" },
  status: { running: "Running", succeeded: "Done", failed: "Failed", aborted: "Aborted", lost: "Lost" },
  kinds: {
    collect: "Collect",
    answer: "Answer",
    label: "Label",
    train: "Train",
    predict: "Predict",
    evaluate: "Evaluate",
    api: "Router model",
    serve: "Gateway",
    replay: "Live replay",
    image: "Image build",
  },
  job: {
    elapsed: "Elapsed",
    spent: "Spent",
    abort: "Abort",
    log: "Log",
    noLog: "No output yet",
    progress: "Progress",
    next: "Next",
    showLog: "Show log",
    hideLog: "Hide log",
  },
  data: {
    sourceTitle: "Data source",
    bundled: "Bundled dataset v1",
    bundledDesc: "The labeled dataset this plugin ships with. Works offline and costs nothing.",
    build: "Build a new dataset",
    buildDesc: (t) => `Collect questions from SuperGPQA, MMLU-Pro, MATH-500, AIME 2025, Big-Math and WebInstruct, have ${t.cheap} answer each three times and ${t.strong} once, then label.`,
    useBundled: "Use the bundled dataset",
    bundledMissing: "This plugin package carries no dataset.",
    runId: "Dataset id",
    size: "Candidate questions",
    seed: "Seed",
    mix: "Source mix",
    mixHint: "A JSON object such as {\"supergpqa\": 2, \"math500\": 1}; empty for the default mix",
    budget: "Labeling budget (CNY)",
    createRun: "Create dataset",
    stepsTitle: "Steps",
    collect: "Collect",
    pilot: "Pilot answer",
    full: "Full answer",
    label: "Label",
    stepIdle: "Not run yet",
    statsTitle: "Statistics",
    statsEmpty: "Per-source statistics appear here once the dataset is labeled.",
    train: "Train",
    val: "Validation",
    test: "Test",
    excluded: "Excluded",
    unanswered: (n) => `${n} more not answered yet`,
    spend: "Labeling spend",
    spendOf: (budget) => `of ${budget}`,
    gateOk: "The label mix passes the gates",
    gateFail: "The label mix is too skewed",
    gateDetail: (t, miss, always) => `${t.Cheap} wrong at least once while ${t.strong} right: ${miss} (needs ≥ 25%); ${t.cheap} right all three times: ${always} (needs ≤ 65%)`,
    sourceTable: (t) => ({ source: "Source", n: "Items", cheap: `${t.Cheap}, first sample`, cheap3: `${t.Cheap} 3/3 right`, strong: `${t.Strong} accuracy`, labels: "Labels 0 / .33 / .67 / 1", spend: "Spend" }),
    histogram: "Label histogram",
    trainVal: "Train + validation",
    bundledRun: "bundled",
  },
  train: {
    paramsTitle: "Hyperparameters",
    method: "Finetuning method",
    lr: "Learning rate",
    epochs: "Epochs",
    batch: "Batch size",
    accum: "Gradient accumulation",
    cutoff: "Cutoff length",
    warmup: "Warmup ratio",
    scheduler: "LR scheduler",
    name: "Output name",
    namePlaceholder: "Empty for an automatic name",
    advanced: "Advanced",
    loraRank: "LoRA rank",
    loraAlpha: "LoRA alpha",
    loraDropout: "LoRA dropout",
    weightDecay: "Weight decay",
    gradNorm: "Max gradient norm",
    loggingSteps: "Logging steps",
    seed: "Seed",
    evalOnVal: "Validation loss every epoch",
    target: "Target",
    targets: { strings: "Difficulty string (0.00–1.00)", count: "Wrong count (0–3)", binary: "Ever wrong (0/1)" },
    binaryCut: "Counts as wrong",
    binaryCuts: { 1: "At least 1 of 3 wrong", 2: "At least 2 of 3 wrong" },
    balance: "Label balance",
    balanceNone: "None",
    balanceOversample: "Oversample rare labels",
    balanceRatio: "Balance ratio",
    template: "Template",
    preview: "Preview command",
    start: "Start",
    abort: "Abort",
    output: "Output",
    loss: "Loss",
    evalLoss: "Validation loss",
    bestStep: (step) => `kept step ${step}`,
    bestCheckpoint: (step) => `Kept checkpoint (step ${step}, best validation AUC)`,
    selectionTitle: "Checkpoints by validation AUC (scored after training)",
    selectionCol: { step: "Step", auc: "Validation AUC", loss: "Validation loss", kept: "" },
    kept: "Kept",
    lossEmpty: "The loss curve appears once training logs its first steps.",
    step: "Step",
    log: "Training log",
    checkpoints: "Checkpoints",
    checkpointsEmpty: "Checkpoints are listed here once training finishes.",
    col: { name: "Name", method: "Method", lr: "LR", epochs: "Epochs", loss: "Final loss", status: "Status", predicted: "Predicted", evaluated: "Evaluated" },
    yes: "Yes",
    no: "No",
    needRun: "Pick or create a dataset on the Data tab first.",
    needDataset: "This dataset is not labeled yet.",
    previewTitle: "Preview command",
    close: "Close",
  },
  evaluate: {
    pickTitle: "Predict and evaluate",
    predict: "Predict validation + test",
    evaluate: "Evaluate",
    tune: "Tuned on validation",
    fixed: "Fixed",
    threshold: "Threshold",
    needCheckpoint: "Pick a checkpoint at the top first.",
    needPredictions: "Run the prediction first.",
    metricsFor: "Results",
    noMetrics: "Savings and accuracy appear here once the checkpoint is evaluated.",
    savings: (t) => `Savings vs. always ${t.strong}`,
    savingsDetail: (p) => `${p} of its cost`,
    routedAcc: "Routed accuracy",
    routedAccDetail: (t, strong, cheap) => `always ${t.strong} ${strong} · always ${t.cheap} ${cheap}`,
    strongShare: (t) => `${t.Strong} share`,
    auc: "Routing AUC",
    aucDetail: (t) => `Separating the questions ${t.cheap} gets wrong`,
    curve: "Cost–accuracy curve",
    curveCaptionX: "Total test cost (CNY)",
    curveCaptionY: "Accuracy",
    sweep: "Threshold sweep",
    policies: (t) => ({ cheap: `Always ${t.cheap}`, strong: `Always ${t.strong}`, routed: "Routed", oracle: "Oracle", random: "Random, same share" }),
    curveLabels: (t) => ({ cheap: t.cheap, strong: t.strong, routed: "Routed", oracle: "Oracle", random: "Random" }),
    policyTable: (t) => ({ policy: "Policy", accuracy: "Accuracy", cost: "Cost", strongShare: `${t.Strong} share` }),
    perSource: "By source",
    col: (t) => ({ source: "Source", n: "Items", routed: "Routed", strong: t.Strong, cheap: t.Cheap, savings: "Savings", share: `${t.Strong} share` }),
    thresholdUsed: (t) => `threshold ${t}`,
    testNote: "These are the test-set results; the threshold is never picked on test.",
    maxDrop: (t) => `Max drop vs. always ${t.strong} (pt)`,
    referenceMark: "Ref. (on test)",
    operatingTitle: "Operating points on test",
    operatingCol: { point: "Point", threshold: "Threshold", accuracy: "Accuracy", savings: (t) => `Savings vs. always ${t.strong}` },
    operatingTuned: "Threshold tuned on validation (the result)",
    operatingReference: "For reference only, chosen on test",
    operatingNever: (t) => `No threshold reaches always ${t.strong}'s accuracy on test`,
    histogram: "Scores by label",
    histogramAxis: "Score (dashed: the threshold)",
    histogramRow: (label, n) => `label ${label} · ${n}`,
    histogramBin: (label, from, to, count) => `label ${label}, score ${from}–${to}: ${count} questions`,
    tunedNote: (t, d, fallback) =>
      fallback
        ? `No threshold on validation stayed within ${d} pt of always ${t.strong}, so the most accurate one is used.`
        : `The threshold is the cheapest one on validation within ${d} pt of always ${t.strong}.`,
    valNote: "These are validation results, the ones the threshold and the training config are tuned on.",
    split: "Split",
    splitVal: "Validation",
    splitTest: "Test",
  },
  deploy: {
    title: "Deployment",
    threshold: "Threshold",
    start: "Deploy",
    stop: "Stop",
    tiers: "Tiers",
    tierPair: (cheap, strong) => `${cheap} / ${strong}`,
    notDeployed: (t) => `Not deployed. Pick a checkpoint and deploy it: the router model runs on the serve GPU, and the gateway in front of it forwards each question to ${t.cheap} or ${t.strong}.`,
    api: "Router model",
    gateway: "Gateway",
    healthy: "Ready",
    starting: "Starting",
    url: "Gateway URL",
    snippets: "Call it",
    copyCurl: "Copy curl",
    copyPython: "Copy Python",
    playground: "Playground",
    question: "Question",
    questionPlaceholder: "Ask something and see which model the router sends it to",
    ask: "Ask",
    asking: "Waiting for the answer",
    score: "Difficulty score",
    model: "Chosen model",
    latency: "Latency",
    cost: "Cost",
    costIfStrong: (t) => `Cost on ${t.strong}`,
    tier: "Chosen tier",
    reasoningTokens: "Reasoning tokens",
    tokensDetail: (prompt, completion) => `input ${prompt} · output ${completion}`,
    answer: "Answer",
    stats: "Cumulative stats",
    requests: "Requests",
    spend: "Spent",
    ifStrong: (t) => `Spend if always ${t.strong}`,
    saved: "Saved",
    liveBudget: "Live-test budget",
    liveBudgetOf: (spent, budget) => `${spent} of ${budget}`,
    replay: "Replay test questions",
    replayN: "Questions",
    replayStart: "Replay",
    replayAcc: "Accuracy",
    recordedStrong: (t, acc) => `recorded ${t.strong} accuracy on the same questions: ${acc}`,
    replayFailed: (n) => `${n} skipped: the gateway did not answer`,
    replaySavings: "Savings",
    needDeploy: "Available once deployed.",
  },
  settings: {
    title: "Settings",
    save: "Save",
    cancel: "Cancel",
    saved: "Saved",
    reset: "Reset to default",
    fields: {
      runRoot: "Dataset folder",
      image: "LlamaFactory image",
      imageDigest: "Image digest",
      trainGpu: "Train / predict GPU",
      serveGpu: "Serve GPU",
      baseModelPath: "Base model path",
      baseModelId: "Base model id (downloaded when the path is missing)",
      hfEndpoint: "Hugging Face endpoint",
      hfHome: "Hugging Face cache",
      downloadProxy: "Download proxy",
      labelBudgetCny: "Labeling budget (CNY)",
      liveBudgetCny: "Live-test budget (CNY)",
      uvPath: "uv path",
      packageDir: "Plugin package folder",
      apiPort: "Router model port",
      gatewayPort: "Gateway port",
    },
    tierFields: { name: "Display name", model: "Model", reasoning_effort: "Reasoning effort", baseUrl: "Base URL", keyFile: "Key file", prices: "Prices (CNY per million tokens: input miss, input hit, output)" },
    tierTitles: { cheap: "Cheap tier", strong: "Strong tier" },
    preset: "Tier preset",
    presetCustom: "Custom",
    hints: {
      keyFile: "Only the path is kept; the pipeline alone reads the key, and it never reaches the browser",
      hfHome: "Empty for the workbench's own cache",
      packageDir: "Empty to find it in the plugin folder",
      uvPath: "Empty to find it on PATH",
      reasoning: "The labels were made with these two tiers; the gateway, the playground and the replay send the same model and effort",
    },
    groups: { storage: "Storage", image: "Image and GPUs", model: "Base model", secrets: "Downloads", budgets: "Budgets", ports: "Ports" },
  },
  errors: { title: "That did not work", next: (next) => `Next: ${next}` },
  preflight: {
    title: "The environment is not ready yet",
    build: "Build image",
    imageBlackwell: "This machine's GPUs are Blackwell (RTX 50 series), which the official LlamaFactory image predates: its torch stops at sm_90. The build puts torch 2.10 for CUDA 12.8 on top of the official image, in about 4 minutes.",
    imageMissing: "The LlamaFactory image named in the settings is not on this machine. Build it from the plugin's Dockerfile, or set another image in the settings.",
    checks: { docker: "Docker", gpus: "GPUs", image: "Image", keyFile: "Key file", uv: "uv", package: "Plugin package" },
  },
};

/** A reasoning effort in words: "low effort". */
export function effortLabel(lang: "zh" | "en", effort: string): string {
  return (lang === "zh" ? EFFORT_ZH : EFFORT_EN)[effort] ?? effort;
}

/**
 * The short names the copy uses for the tiers: the model names when they differ (hy4-flash, hy4),
 * the efforts when both tiers are one model (low effort, high effort).
 */
export function tierNames(lang: "zh" | "en", tiers: { cheap: { name: string; reasoning_effort: string }; strong: { name: string; reasoning_effort: string } }): TierNames {
  if (tiers.cheap.name !== tiers.strong.name)
    return { cheap: tiers.cheap.name, strong: tiers.strong.name, Cheap: tiers.cheap.name, Strong: tiers.strong.name };
  const cheap = effortLabel(lang, tiers.cheap.reasoning_effort);
  const strong = effortLabel(lang, tiers.strong.reasoning_effort);
  return { cheap, strong, Cheap: lang === "en" ? cap(cheap) : cheap, Strong: lang === "en" ? cap(strong) : strong };
}

/** A tier as the page names it: "hy4-flash · no thinking", "DeepSeek V4.1 Flash · low effort". */
export function tierLabel(lang: "zh" | "en", tier: { name: string; reasoning_effort: string }): string {
  const effort = (lang === "zh" ? EFFORT_ZH : EFFORT_EN)[tier.reasoning_effort] ?? tier.reasoning_effort;
  return `${tier.name} · ${effort}`;
}

export const DICTIONARIES: Record<"zh" | "en", Strings> = { zh, en };
