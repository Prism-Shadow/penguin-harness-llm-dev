/**
 * The workbench's settings: every path, image, GPU, port and budget the jobs use, each with a
 * default. State keeps only what was changed, so a new default reaches everyone who never
 * touched that setting.
 */
import path from "node:path";
import { badRequest } from "./errors.js";
import { defaultTiers, patchTiers } from "./tiers.js";
import type { Settings } from "./types.js";
import { absolutePath, number, object } from "./validate.js";

/**
 * The image every GPU job runs: the official LlamaFactory image plus a torch built for CUDA 12.8,
 * which RTX 50xx (Blackwell, sm_120) needs and the official image predates. Built from the
 * plugin's `docker/Dockerfile` (POST /image/build). The digest is the image id of the build the
 * recipes were proven on; another machine's build has its own, which is fine.
 */
export const DEFAULT_IMAGE = "llamafactory:router-lab";
export const DEFAULT_IMAGE_DIGEST = "sha256:162f249b771c1a9052f2771fd4cea548f217214057e13e54a40155ac08eb97e3";
/** The official image the Dockerfile builds on. */
export const BASE_IMAGE = "hiyouga/llamafactory:latest";

export function defaultSettings(dirs: { dataDir: string; cacheDir: string }): Settings {
  return {
    runRoot: path.join(dirs.dataDir, "runs"),
    image: DEFAULT_IMAGE,
    imageDigest: DEFAULT_IMAGE_DIGEST,
    trainGpu: 0,
    serveGpu: 1,
    baseModelPath: "/home/zhengyw/llm-dev-cache/models/Qwen3.5-0.8B",
    baseModelId: "Qwen/Qwen3.5-0.8B",
    hfEndpoint: "https://hf-mirror.com",
    hfHome: "",
    downloadProxy: "",
    labelBudgetCny: 100,
    liveBudgetCny: 5,
    uvPath: "",
    packageDir: "",
    apiPort: 18601,
    gatewayPort: 18600,
    tiers: defaultTiers(),
  };
}

const PATHS = ["runRoot", "baseModelPath"] as const;
const OPTIONAL_PATHS = ["hfHome", "uvPath", "packageDir"] as const;
const PORT = { min: 1024, max: 65535, integer: true };

/** The settings in effect: the defaults under whatever was saved. */
export function effectiveSettings(saved: Partial<Settings>, defaults: Settings): Settings {
  return { ...defaults, ...saved, tiers: { ...defaults.tiers, ...saved.tiers } };
}

/**
 * Checks a PUT body against the settings' types and answers the fields to save. A field set to
 * null goes back to its default.
 */
export function parseSettingsPatch(body: unknown, current: Partial<Settings>): Partial<Settings> {
  const patch = object(body);
  const next: Partial<Settings> = { ...current };
  const known = new Set<string>([
    ...PATHS,
    ...OPTIONAL_PATHS,
    "image",
    "imageDigest",
    "baseModelId",
    "hfEndpoint",
    "downloadProxy",
    "trainGpu",
    "serveGpu",
    "labelBudgetCny",
    "liveBudgetCny",
    "apiPort",
    "gatewayPort",
    "tiers",
  ]);
  for (const [key, value] of Object.entries(patch)) {
    if (!known.has(key))
      throw badRequest("unknown_setting", `No setting named ${key}`, "GET /settings lists the settings.");
    const field = key as keyof Settings;
    if (value === null) {
      delete next[field];
      continue;
    }
    switch (field) {
      case "runRoot":
      case "baseModelPath":
        next[field] = absolutePath(value, field);
        break;
      case "hfHome":
      case "uvPath":
      case "packageDir":
        next[field] = value === "" ? "" : absolutePath(value, field);
        break;
      case "image":
        next.image = imageRef(value);
        break;
      case "imageDigest":
        if (typeof value !== "string" || (value !== "" && !/^sha256:[0-9a-f]{64}$/.test(value)))
          throw badRequest("invalid_digest", "imageDigest must be sha256:<64 hex> or empty", "Copy the digest `docker image inspect` prints.");
        next.imageDigest = value;
        break;
      case "baseModelId":
        if (typeof value !== "string" || !/^[\w.-]+\/[\w.-]+$/.test(value))
          throw badRequest("invalid_model_id", "baseModelId must look like owner/name", "Send a Hugging Face model id.");
        next.baseModelId = value;
        break;
      case "hfEndpoint":
      case "downloadProxy":
        if (typeof value !== "string" || (value !== "" && !/^https?:\/\/[^\s]+$/.test(value)))
          throw badRequest("invalid_url", `${field} must be an http(s) URL or empty`, `Send ${field} as a URL.`);
        next[field] = value;
        break;
      case "trainGpu":
      case "serveGpu":
        next[field] = number(value, field, 0, { min: 0, max: 15, integer: true });
        break;
      case "labelBudgetCny":
        next.labelBudgetCny = number(value, field, 100, { min: 0, max: 1000 });
        break;
      case "liveBudgetCny":
        next.liveBudgetCny = number(value, field, 5, { min: 0, max: 100 });
        break;
      case "apiPort":
      case "gatewayPort":
        next[field] = number(value, field, 0, PORT);
        break;
      case "tiers":
        // Merged per tier and field into what is in effect, so a patch names only what changes.
        next.tiers = patchTiers(next.tiers ?? defaultTiers(), value);
        break;
    }
  }
  return next;
}

function imageRef(value: unknown): string {
  if (typeof value !== "string" || !/^[a-z0-9][\w./:@-]{0,254}$/i.test(value))
    throw badRequest("invalid_image", "image must be a Docker image reference", "Send an image like hiyouga/llamafactory:<tag>.");
  return value;
}
