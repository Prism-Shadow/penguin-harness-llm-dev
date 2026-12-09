/**
 * What the AI assists ask the Agent. Each asks for judgement only — a config, a diagnosis, a
 * ready machine — and says plainly that starting a run is the user's confirm in the workbench:
 * the page shows the draft as a checklist under the Agent's answer, and the run starts only when
 * the user confirms it. Every path the Agent needs is named here, from the work folder in effect.
 *
 * The configure assist is also how data comes in: asked for a dataset that is not there yet,
 * the Agent fetches or prepares it, writes it into the datasets folder and registers it — so the
 * user never has to upload a file by hand.
 */
import type { DatasetInfo, EnvReport, FailureKind } from "./types.js";
import type { Places } from "./work-folder.js";

export type Lang = "zh" | "en";

/** The checklist's confirm button, as the user sees it. */
const CONFIRM = { zh: "「确认并开始训练」", en: "\u201cConfirm and start training\u201d" } as const;
const LANGUAGE = { zh: "Simplified Chinese", en: "English" } as const;

function noTraining(lang: Lang): string {
  return [
    "Do NOT start training: do not run `llamafactory-cli train`, `docker run` of a LlamaFactory image, `lf.mjs launch`, or anything else that trains or occupies a GPU for long.",
    `The workbench shows what you draft to the user as a checklist they can edit, and the run starts only when they press its ${CONFIRM[lang]} button.`,
  ].join(" ");
}

/** The page shows each tool call's description while the Agent works: in the user's language. */
function stepRule(lang: Lang): string {
  return `The user watches your steps on the workbench page as they happen: write the description of every command or tool call in ${LANGUAGE[lang]}, one short plain sentence (what, not how).`;
}

/**
 * What the page shows of an assist is the `summary` it writes, never its final message: plain
 * words for the user, above the checklist of its draft.
 */
function summaryRules(lang: Lang): string {
  return [
    `The "summary" is shown to the user above the checklist: 2 to 4 short sentences in ${LANGUAGE[lang]}, ${lang === "zh" ? "at most 120 characters" : "at most 60 words"} in all, no lists or headings.`,
    "Say only what matters to the user: what you did (data brought in, how many rows) and the plan in a sentence — the checklist below it shows every value with your reasons, so do not repeat them all.",
    "Never mention file paths, file names, folders, YAML keys or values in code form, ids, or the files you wrote; never describe this protocol.",
    `If you refer to the button that starts the run, call it ${CONFIRM[lang]}.`,
  ].join(" ");
}

const CONFIG_RULES = [
  "Rules for the config file:",
  "- Flat `key: value` lines only — no nested mappings, no lists, no block scalars. Comments are fine.",
  "- `model_name_or_path`: a Hugging Face model id (for example `Qwen/Qwen3.5-0.8B`); LlamaFactory downloads it. Never a local path.",
  "- `template`: the model family's LlamaFactory template, the same one in every stage. Qwen3.5 → `qwen3_5` with `enable_thinking: false`; Qwen3 → `qwen3` with `enable_thinking: false`; Qwen2.5 → `qwen`; Llama 3.x → `llama3`; Gemma 3 → `gemma3`; GLM-4 → `glm4`; Mistral → `mistral`.",
  "- `dataset_dir`: exactly `<datasets>` (the user's datasets folder, named below) or `<builtin>` (LlamaFactory's demo data in its Docker image). Write no `output_dir`: the workbench sets it. No other value may be an absolute path, start with `~` or contain `..`.",
  "- `stage`: `sft`, `dpo` or `pt`, with `do_train: true`. `finetuning_type`: `lora` (with `lora_rank`, `lora_alpha` = 2 × rank, `lora_target: all`) or `full`.",
  "- Size it to the GPUs' free memory: LoRA of a 1B model fits easily on one 24–32 GB GPU; full fine-tuning needs roughly 16× the parameter count in GB. Lower `per_device_train_batch_size` and raise `gradient_accumulation_steps` to keep the effective batch when memory is short.",
  "- Keep `logging_steps: 1`, `plot_loss: true`, `report_to: none`, `bf16: true`. For an eval curve set `val_size` (for example 0.1) with `eval_strategy: steps` and `eval_steps`.",
  "- Do not set `trust_remote_code: true` unless the model cannot load without it.",
].join("\n");

function machine(env: EnvReport): string {
  const gpus =
    env.gpus.length === 0
      ? "no GPUs found"
      : env.gpus
          .map((g) => {
            const use = g.run !== null ? `, used by the run ${g.run}` : g.external ? ", used by another process" : ", free";
            return `GPU ${g.index}: ${g.name}, ${Math.round(g.memoryUsedMiB / 1024)} of ${Math.round(g.memoryTotalMiB / 1024)} GB in use${use}`;
          })
          .join("; ");
  const runner = env.runner === "cli" ? "llamafactory-cli on PATH" : env.runner === "docker" ? `Docker, image ${env.image?.name ?? "?"}` : "nothing yet";
  return `This machine: ${gpus}. Runs start with ${runner}.`;
}

function datasetList(builtin: readonly DatasetInfo[], user: readonly DatasetInfo[], places: Places, builtinOk: boolean): string {
  const line = (d: DatasetInfo) => `${d.name} (${d.format ?? "format unknown"}${d.rows !== null ? `, ${d.rows} rows` : ""}, for ${d.stages.join("/")})`;
  const parts = [
    builtinOk
      ? `Built-in (dataset_dir: <builtin>): ${builtin.map(line).join("; ")}.`
      : "Built-in demo datasets are not available here (they come with the Docker image).",
    user.length > 0
      ? `The user's (dataset_dir: <datasets>): ${user.map(line).join("; ")}.`
      : "The user has no datasets of their own yet.",
    `The user's datasets folder is ${places.datasetsDir}; its registry is ${places.datasetsDir}/dataset_info.json (LlamaFactory's format). You may read files there to check the data.`,
  ];
  return parts.join("\n");
}

/** How the Agent brings in a dataset the user asks for: into the folder, then registered. */
function addingData(places: Places): string {
  return [
    "When the user asks for data that is not listed above (a Hugging Face dataset, a file at a URL or on this machine, data you generate), bring it in yourself — the user should not have to upload anything:",
    `1. Write it as one .json (a JSON array) or .jsonl file directly in ${places.datasetsDir} — no subfolder, no link — in one of LlamaFactory's formats: alpaca ({"instruction", "input", "output"}), ShareGPT ({"conversations": [{"from", "value"}]}), OpenAI messages ({"messages": [{"role", "content"}]}), preference pairs ({"instruction", "input", "chosen", "rejected"}) or plain text ({"text"}). Convert other shapes; keep the rows as they are otherwise.`,
    "2. Register it: run your use-llamafactory Skill's helper, `node <that Skill's folder>/scripts/lf.mjs register <file name> [dataset name]`" +
      ` (if node is not on PATH, use the Node that runs PenguinHarness: ${JSON.stringify(process.execPath)}).` +
      " It detects the format, counts the rows and writes the entry. If the helper cannot reach the workbench, add the entry to dataset_info.json yourself (`file_name` plus `formatting` and `columns` for the format).",
    "3. Use it in the config with `dataset_dir: <datasets>` and its dataset name.",
    "If the request names data you cannot find, say so in the summary.",
  ].join("\n");
}

function draftFiles(places: Places, id: string, lang: Lang): string {
  const example = lang === "zh" ? "约 3 分钟" : "about 3 min";
  return [
    "When you are done, write two files:",
    `1. ${places.draftsDir}/${id}.yaml — the LlamaFactory config, following the rules above;`,
    `2. ${places.draftsDir}/${id}.json — {"name": "<a new run name: letters, digits, '.', '_' and '-' only, saying what it is, and no folder in ${places.runsRoot} yet>", "gpus": [<GPU indexes to use>], "summary": "<see below>", "why": {"model": "…", "dataset": "…", "method": "…", "learning_rate": "…", "length": "…", "lora_rank": "…", "batch": "…", "gpu": "…", "name": "…"}, "estimate": "<how long the run should take, e.g. ${example}>"}.`,
    `"why" holds one plain line per key, in ${LANGUAGE[lang]}, at most 120 characters each, saying why you chose that value for this user (leave out lora_rank for full fine-tuning). "estimate" is a rough time for the whole run, including the model download the first time, in at most 60 characters.`,
    `The workbench shows both to the user as a checklist under your summary: each value with your why beside it, editable, and ${CONFIRM[lang]}.`,
  ].join("\n");
}

/** When the Agent may ask back instead of drafting. */
const ASKING =
  "If the request leaves out something you cannot reasonably choose yourself, you may ask one short question in the summary instead and write only the .json (no .yaml); the user answers in the conversation. Otherwise do not ask: choose sensible values and give your reasons in \"why\".";

export interface ConfigureForm {
  id: string;
  lang: Lang;
  request: string;
  yaml: string;
  name: string;
  gpus: readonly number[];
  env: EnvReport;
  builtin: readonly DatasetInfo[];
  user: readonly DatasetInfo[];
  places: Places;
  /** follow-up: the runs the user already started from this conversation's checklists. */
  started?: readonly string[];
}

export function configurePrompt(o: ConfigureForm): string {
  return [
    "You are helping the user configure a LlamaFactory fine-tuning run in the LlamaFactory workbench.",
    noTraining(o.lang),
    stepRule(o.lang),
    "",
    "What the user wants:",
    o.request.trim(),
    "",
    "The config to start from (the workbench's defaults, LlamaFactory YAML; change whatever the request needs):",
    "```yaml",
    o.yaml.trim(),
    "```",
    `Run name so far: ${o.name || "(none)"}. GPUs so far: ${o.gpus.length > 0 ? o.gpus.join(", ") : "none"}.`,
    "",
    machine(o.env),
    datasetList(o.builtin, o.user, o.places, o.env.builtinDatasets),
    "",
    addingData(o.places),
    "",
    CONFIG_RULES,
    "",
    draftFiles(o.places, o.id, o.lang),
    "",
    "If the request cannot be met (no such data, the model will not fit), say so in the summary and still write the closest config.",
    ASKING,
    summaryRules(o.lang),
    "Your final message is not shown to the user: one short line is enough.",
  ].join("\n");
}

/**
 * The next message of the same conversation: the Session already holds the rules and what the
 * Agent found, so this carries what changed — the request, the newest checklist as the user left
 * it, the runs already started from it, the data now listed — and where this turn's draft goes.
 */
export function followUpPrompt(o: ConfigureForm): string {
  const started = o.started ?? [];
  return [
    "The user follows up in the LlamaFactory workbench. Every rule of the first message still holds: do NOT start training.",
    stepRule(o.lang),
    "",
    "What the user says now:",
    o.request.trim(),
    "",
    "The newest checklist as the user left it (they may have edited it):",
    "```yaml",
    o.yaml.trim(),
    "```",
    `Run name in it: ${o.name || "(none)"}. GPUs in it: ${o.gpus.length > 0 ? o.gpus.join(", ") : "none"}.`,
    ...(started.length > 0
      ? [`The user already started these runs from earlier checklists in this conversation: ${started.join(", ")}. They are fixed: a change means a new run with a new name, never one of these names.`]
      : []),
    "",
    machine(o.env),
    datasetList(o.builtin, o.user, o.places, o.env.builtinDatasets),
    "",
    "Bring in any data the request needs as before (into the datasets folder, then registered with the helper).",
    draftFiles(o.places, o.id, o.lang),
    "Write both files even when the config does not change, with a summary of what this turn did.",
    ASKING,
    summaryRules(o.lang),
    "Your final message is not shown to the user: one short line is enough.",
  ].join("\n");
}

export function diagnosePrompt(o: {
  id: string;
  lang: Lang;
  run: string;
  runDir: string;
  error: string | null;
  kind: FailureKind | null;
  env: EnvReport;
  builtin: readonly DatasetInfo[];
  user: readonly DatasetInfo[];
  places: Places;
}): string {
  return [
    `A LlamaFactory run started from the workbench failed: ${o.run}. Find out why and propose a fixed config.`,
    noTraining(o.lang),
    "",
    `The run's folder is ${o.runDir}: \`config.yaml\` is the config it ran with, \`running_log.txt\` its output (read the end of it), \`launch.json\` how it was started.`,
    o.error !== null ? `The error line the workbench found: ${o.error}` : "The workbench found no error line; the log may say more.",
    "",
    machine(o.env),
    datasetList(o.builtin, o.user, o.places, o.env.builtinDatasets),
    "",
    CONFIG_RULES,
    "",
    "If the fix is in the config:",
    draftFiles(o.places, o.id, o.lang),
    `Name it after the failed run with the next number (\`${o.run}-2\` or the next free one).`,
    `If the fix is not in the config (the machine, a driver, an image), write no YAML: write only ${o.places.draftsDir}/${o.id}.json as {"summary": "<the cause, and what the user should do>"}.`,
    "",
    "In the summary, say the cause first in one or two plain sentences (what went wrong, not where), then what you changed.",
    summaryRules(o.lang),
    "Your final message is not shown to the user: one short line is enough.",
  ].join("\n");
}

export function preparePrompt(o: { env: EnvReport; dockerfileHint: string; lang: Lang }): string {
  const missing =
    o.env.missing === "no_runner"
      ? "neither `llamafactory-cli` nor Docker is available to the PenguinHarness server"
      : o.env.missing === "no_image"
        ? `Docker has no LlamaFactory image that runs on these GPUs${o.env.needsCu128 ? " (they are compute capability 12.x — RTX 50xx / Blackwell — which needs torch built for CUDA 12.8 or newer)" : ""}`
        : o.env.missing === "no_gpu"
          ? "no NVIDIA GPU was found (nvidia-smi fails or lists none)"
          : "the image check has not finished";
  return [
    `The LlamaFactory workbench cannot start runs on this machine yet: ${missing}. Make it ready.`,
    "Do NOT start any training run.",
    "",
    machine(o.env),
    `Images Docker has now: ${o.env.images.length > 0 ? o.env.images.map((i) => `${i.name} (${i.usable === null ? "not checked yet" : i.usable ? "runs on these GPUs" : "does not run on these GPUs"})`).join("; ") : "none with LlamaFactory in its name"}.`,
    "",
    "Ready means one of:",
    "- `llamafactory-cli` is on the PATH the PenguinHarness server runs with; or",
    "- Docker with the NVIDIA runtime has a LlamaFactory image (its name must contain `llamafactory`) whose torch runs on these GPUs:",
    "  - GPUs below compute capability 12: `docker pull hiyouga/llamafactory:latest` (about 9 GB);",
    `  - compute capability 12.x: build ${o.dockerfileHint}: \`docker build -t llamafactory:cu128 <that folder>\`. It downloads about 4 GB and takes several minutes: run it in the background and follow it until it ends.`,
    "Check the result with `docker run --rm --gpus all <image> python -c \"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())\"`.",
    "If something needs the user — installing Docker or the NVIDIA driver or container toolkit, sudo, a login — stop and say exactly what they need to do.",
    "",
    `Finish with a short answer in ${LANGUAGE[o.lang]}, at most four sentences without file paths: what you did, and whether the workbench can start runs now.`,
  ].join("\n");
}
