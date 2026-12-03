/**
 * The two tiers the router chooses between, and the one place their settings are read: the
 * labeling plan (`answer`), the gateway (`serve`), the playground and the live replay all use
 * exactly these, so live calls are the same model and reasoning effort the labels were made with.
 *
 * The default pair is TokenDance's hy4-flash with thinking off (cheap) and hy4 in its default
 * thinking mode (strong), each priced from its own table; DeepSeek V4.1 Flash at reasoning effort
 * low and high is the other preset (`tierPresets`).
 */
import os from "node:os";
import path from "node:path";
import { badRequest } from "./errors.js";
import type { Reasoning } from "./types.js";
import { REASONING } from "./types.js";
import { absolutePath, number, object } from "./validate.js";

/** CNY per million tokens. */
export interface Prices {
  inputMiss: number;
  inputHit: number;
  output: number;
}

export interface TierPrices extends Prices {
  /** The off-peak tariff, when the provider has one. Reported costs use the peak (list) price. */
  offPeak?: Prices;
}

export interface Tier {
  /** What the UI calls the model: "DeepSeek V4.1 Flash". */
  name: string;
  provider: string;
  /** The OpenAI-compatible base URL. */
  baseUrl: string;
  model: string;
  /** Sent as the request's `reasoning_effort`; `default` sends none. */
  reasoning_effort: Reasoning;
  /** The file holding the provider's key. Only the path is handled here; the pipeline reads it. */
  keyFile: string;
  prices: TierPrices;
}

export interface Tiers {
  cheap: Tier;
  strong: Tier;
}

export type TierName = keyof Tiers;
export const TIER_NAMES: readonly TierName[] = ["cheap", "strong"];

/**
 * TokenDance's billed rates (`pricing.items`), read 2026-11-28 from
 * https://tokendance.space/portal/api/models/<id>. Each tier is priced from its own table.
 */
export const HY4_FLASH_PRICES: TierPrices = { inputMiss: 0.25, inputHit: 0.01, output: 1 };
export const HY4_PRICES: TierPrices = { inputMiss: 3, inputHit: 0.15, output: 9 };

/**
 * DeepSeek's official prices, read 2026-11-28 from
 * https://api-docs.deepseek.com/zh-cn/quick_start/pricing. Peak hours (Beijing time) are Mon–Fri
 * outside public holidays, 9:00–12:00 and 14:00–18:00; everything else is off-peak.
 */
export const DEEPSEEK_PRICES: TierPrices = {
  inputMiss: 2,
  inputHit: 0.04,
  output: 8,
  offPeak: { inputMiss: 1, inputHit: 0.02, output: 4 },
};

const keyFileFor = (provider: string, env: string) => process.env[env] ?? path.join(os.homedir(), ".config", "router-lab", `${provider}-key`);

export type PresetName = "tokendance" | "deepseek";
export const PRESET_NAMES: readonly PresetName[] = ["tokendance", "deepseek"];

/**
 * The tier pairs a user can pick whole:
 * - `tokendance` (the default): hy4-flash with thinking off, and hy4 in its default thinking
 *   mode, each at its own TokenDance price;
 * - `deepseek`: one model, DeepSeek V4.1 Flash, at reasoning effort low and high, the same unit
 *   price on both, so routing saves only reasoning tokens.
 */
export function tierPresets(): Record<PresetName, Tiers> {
  const tokendance = (name: string, model: string, reasoning_effort: Reasoning, prices: TierPrices): Tier => ({
    name,
    provider: "tokendance",
    baseUrl: "https://tokendance.space/gateway/v1",
    model,
    reasoning_effort,
    keyFile: keyFileFor("tokendance", "TOKENDANCE_KEY_FILE"),
    prices: structuredClone(prices),
  });
  const deepseek = (reasoning_effort: Reasoning): Tier => ({
    name: "DeepSeek V4.1 Flash",
    provider: "deepseek",
    baseUrl: "https://api.deepseek.com",
    model: "deepseek-flash",
    reasoning_effort,
    keyFile: keyFileFor("deepseek", "DEEPSEEK_KEY_FILE"),
    prices: structuredClone(DEEPSEEK_PRICES),
  });
  return {
    tokendance: {
      cheap: tokendance("hy4-flash", "hy4-flash", "none", HY4_FLASH_PRICES),
      strong: tokendance("hy4", "hy4", "default", HY4_PRICES),
    },
    deepseek: { cheap: deepseek("low"), strong: deepseek("high") },
  };
}

export function defaultTiers(): Tiers {
  return tierPresets().tokendance;
}

/**
 * Whether the two tiers are one model at two reasoning efforts: then a cheap answer's cost at
 * the strong tier is the labels' measured strong-to-cheap cost ratio; between two models it is the
 * same usage at the strong tier's price, and there is no ratio.
 */
export const sameModel = (tiers: Tiers): boolean => tiers.cheap.provider === tiers.strong.provider && tiers.cheap.model === tiers.strong.model;

/**
 * `provider/model@effort`, the spec the pipeline's plan and gateway take (no `@effort` for
 * `default`). The provider is explicit, so a tier never depends on the pipeline's model table.
 */
export const tierSpec = (tier: Tier): string =>
  `${tier.provider}/${tier.model}${tier.reasoning_effort === "default" ? "" : `@${tier.reasoning_effort}`}`;

/**
 * Each provider the tiers use with its key file and base URL, as the pipeline's repeatable
 * `--key-file PROVIDER=PATH` and `--base-url PROVIDER=URL` take them. Two tiers of one provider
 * must agree on both.
 */
export function tierProviders(tiers: Tiers): { provider: string; keyFile: string; baseUrl: string }[] | { clash: string } {
  const out = new Map<string, { provider: string; keyFile: string; baseUrl: string }>();
  for (const tier of [tiers.cheap, tiers.strong]) {
    const seen = out.get(tier.provider);
    if (seen && (seen.keyFile !== tier.keyFile || seen.baseUrl !== tier.baseUrl)) return { clash: tier.provider };
    out.set(tier.provider, { provider: tier.provider, keyFile: tier.keyFile, baseUrl: tier.baseUrl });
  }
  return [...out.values()];
}

/** The labeling plan the tiers imply: three cheap samples and one strong. */
export const tierPlan = (tiers: Tiers): string => `${tierSpec(tiers.cheap)}:3,${tierSpec(tiers.strong)}:1`;

function prices(value: unknown, field: string, fallback: TierPrices): TierPrices {
  const b = object(value, field);
  const read = (src: Record<string, unknown>, base: Prices, at: string): Prices => ({
    inputMiss: number(src.inputMiss, `${at}.inputMiss`, base.inputMiss, { min: 0, max: 1000 }),
    inputHit: number(src.inputHit, `${at}.inputHit`, base.inputHit, { min: 0, max: 1000 }),
    output: number(src.output, `${at}.output`, base.output, { min: 0, max: 1000 }),
  });
  const out: TierPrices = read(b, fallback, field);
  if (b.offPeak === null) return out;
  const offPeak = b.offPeak === undefined ? fallback.offPeak : read(object(b.offPeak, `${field}.offPeak`), fallback.offPeak ?? out, `${field}.offPeak`);
  return offPeak ? { ...out, offPeak } : out;
}

/** Merges a patch into one tier, checking every field it touches. */
function patchTier(current: Tier, value: unknown, at: string): Tier {
  const b = object(value, at);
  const next: Tier = structuredClone(current);
  for (const [key, v] of Object.entries(b)) {
    switch (key) {
      case "name":
        if (typeof v !== "string" || v.trim() === "" || v.length > 60) throw badRequest("invalid_tier", `${at}.name must be 1-60 characters`, "Send a short name.");
        next.name = v;
        break;
      case "provider":
      case "model":
        if (typeof v !== "string" || !/^[\w.-]{1,64}$/.test(v)) throw badRequest("invalid_tier", `${at}.${key} must be an id`, `Send ${key} as letters, digits, '.', '_' or '-'.`);
        next[key] = v;
        break;
      case "baseUrl":
        if (typeof v !== "string" || !/^https?:\/\/[^\s]+$/.test(v)) throw badRequest("invalid_tier", `${at}.baseUrl must be an http(s) URL`, "Send the provider's OpenAI-compatible base URL.");
        next.baseUrl = v.replace(/\/+$/, "");
        break;
      case "reasoning_effort":
        if (typeof v !== "string" || !REASONING.includes(v as Reasoning))
          throw badRequest("invalid_reasoning", `${at}.reasoning_effort must be one of ${REASONING.join(", ")}`, `Send one of: ${REASONING.join(", ")}.`);
        next.reasoning_effort = v as Reasoning;
        break;
      case "keyFile":
        next.keyFile = absolutePath(v, `${at}.keyFile`);
        break;
      case "prices":
        next.prices = prices(v, `${at}.prices`, current.prices);
        break;
      default:
        throw badRequest("unknown_setting", `No tier field ${at}.${key}`, "A tier has name, provider, baseUrl, model, reasoning_effort, keyFile and prices.");
    }
  }
  return next;
}

/** A `tiers` patch merged into the tiers in effect; null for a tier resets it. */
export function patchTiers(current: Tiers, value: unknown): Tiers {
  const b = object(value, "tiers");
  const defaults = defaultTiers();
  let next: Tiers = structuredClone(current);
  // `{preset}` takes a whole pair first; fields beside it then change that pair.
  if (b.preset !== undefined) {
    if (typeof b.preset !== "string" || !PRESET_NAMES.includes(b.preset as PresetName))
      throw badRequest("invalid_preset", `tiers.preset must be one of ${PRESET_NAMES.join(", ")}`, `Send one of: ${PRESET_NAMES.join(", ")}.`);
    next = tierPresets()[b.preset as PresetName];
  }
  for (const [key, v] of Object.entries(b)) {
    if (key === "preset") continue;
    if (!TIER_NAMES.includes(key as TierName)) throw badRequest("unknown_setting", `No tier named ${key}`, "The tiers are cheap and strong.");
    const name = key as TierName;
    next[name] = v === null ? defaults[name] : patchTier(next[name], v, `tiers.${name}`);
  }
  return next;
}
