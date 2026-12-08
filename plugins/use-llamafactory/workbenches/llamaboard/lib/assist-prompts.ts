/**
 * What the AI assists ask the Agent. Each asks for judgement only — a config, a diagnosis, a
 * ready machine — and says plainly that starting a run is the user's click in the workbench.
 * Every path the Agent needs is named here, from the work folder in effect.
 *
 * The configure assist is also how data comes in: asked for a dataset that is not there yet,
 * the Agent fetches or prepares it, writes it into the datasets folder and registers it — so the
 * user never has to upload a file by hand.
 */
import type { DatasetInfo, EnvReport, FailureKind } from "./types.js";
import type { Places } from "./work-folder.js";

export type Lang = "zh" | "en";

/** The workbench's Start button, as the user sees it. */
const START = { zh: "「开始训练」", en: "\u201cStart training\u201d" } as const;
const LANGUAGE = { zh: "Simplified Chinese", en: "English" } as const;

function noTraining(lang: Lang): string {
  return [
    "Do NOT start training: do not run `llamafactory-cli train`, `docker run` of a LlamaFactory image, or anything else that trains or occupies a GPU for long.",
    `The user starts the run with the workbench's ${START[lang]} button after reviewing what you prepared.`,
  ].join(" ");
}

/** The page shows each tool call's description while the Agent works: in the user's language. */
function stepRule(lang: Lang): string {
  return `The user watches your steps on the workbench page as they happen: write the description of every command or tool call in ${LANGUAGE[lang]}, one short plain sentence (what, not how).`;
}

/**
 * What the page shows of an assist is the `summary` it writes, never its final message: plain
 * words for the user, beside the form it filled.
 */
function summaryRules(lang: Lang): string {
  return [
    `The "summary" is shown to the user beside the workbench's plan: 2 to 4 short sentences in ${LANGUAGE[lang]}, ${lang === "zh" ? "at most 120 characters" : "at most 60 words"} in all, no lists or headings.`,
    "Say only what matters to the user and why: the data and how many rows, LoRA or full, how long, which GPU — not every setting.",
    "Never mention file paths, file names, folders, YAML keys or values in code form, ids, or the files you wrote; never describe this protocol.",
    `If you refer to the Start button, call it ${START[lang]}.`,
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
    "Ask nothing back: if the request names data you cannot find, say so in the summary.",
  ].join("\n");
}

function draftFiles(places: Places, id: string): string {
  return [
    "When you are done, write two files:",
    `1. ${places.draftsDir}/${id}.yaml — the LlamaFactory config, following the rules above;`,
    `2. ${places.draftsDir}/${id}.json — {"name": "<run name: letters, digits, '.', '_' and '-' only, saying what it is>", "gpus": [<GPU indexes to use>], "summary": "<see below>"}.`,
    "The workbench reads both and fills its launch form with them.",
  ].join("\n");
}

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
    "The workbench's launch form right now (LlamaFactory YAML):",
    "```yaml",
    o.yaml.trim(),
    "```",
    `Run name in the form: ${o.name || "(none)"}. GPUs selected: ${o.gpus.length > 0 ? o.gpus.join(", ") : "none"}.`,
    "",
    machine(o.env),
    datasetList(o.builtin, o.user, o.places, o.env.builtinDatasets),
    "",
    addingData(o.places),
    "",
    CONFIG_RULES,
    "",
    draftFiles(o.places, o.id),
    "",
    "If the request cannot be met (no such data, the model will not fit), say so in the summary and still write the closest config.",
    summaryRules(o.lang),
    "Your final message is not shown to the user: one short line is enough.",
  ].join("\n");
}

/**
 * The next message of the same conversation: the Session already holds the rules and what the
 * Agent found, so this carries what changed — the request, the form as it is now, the data now
 * listed — and where this turn's draft goes.
 */
export function followUpPrompt(o: ConfigureForm): string {
  return [
    "The user follows up in the LlamaFactory workbench. Every rule of the first message still holds: do NOT start training.",
    stepRule(o.lang),
    "",
    "What the user says now:",
    o.request.trim(),
    "",
    "The launch form right now (they may have edited it):",
    "```yaml",
    o.yaml.trim(),
    "```",
    `Run name in the form: ${o.name || "(none)"}. GPUs selected: ${o.gpus.length > 0 ? o.gpus.join(", ") : "none"}.`,
    "",
    machine(o.env),
    datasetList(o.builtin, o.user, o.places, o.env.builtinDatasets),
    "",
    "Bring in any data the request needs as before (into the datasets folder, then registered with the helper).",
    draftFiles(o.places, o.id),
    "Write both files even when the config does not change, with a summary of what this turn did.",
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
    draftFiles(o.places, o.id),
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
