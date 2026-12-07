// The model registry (spe/models.yaml) as seen from TypeScript: model lookup, the thinking
// policy, usage normalisation and pricing. Every rule here mirrors spe/registry.py and
// spe/providers/base.py; test/registry_parity.py and test/llm/parity.test.ts check that the
// two agree for every registry model.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parse as parseYaml } from "yaml";
import type { Provider } from "../contract.ts";

export const DEFAULT_REGISTRY_PATH = fileURLToPath(new URL("../../../../spe/models.yaml", import.meta.url));
export const PER_MTOK = 1_000_000;
export const EXPERIMENT_BUDGET_TOKENS = 2048;
export const CHARS_PER_TOKEN_ESTIMATE = 3;

export type ApiName = "messages" | "responses" | "chat_completions";

export interface Prices {
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  cache_write_long: number;
}

export interface ModelInfo {
  id: string;
  apiIds: string[];
  provider: Provider;
  api: ApiName;
  family: string;
  contextWindow: number;
  maxOutput: number;
  prices: Prices;
  longPromptThreshold: number | null;
  longPromptPrices: Prices | null;
  effort: { supported: boolean; levels: string[]; default: string | null };
  thinking: { style: string; allowedTypes: string[]; display: boolean };
  // hf only
  returnedModelIds: string[];
  baseUrl: string | null;
  servedBy: string | null;
  sampling: Record<string, number> | null;
  supportsTools: boolean;
  apiKeyEnv: string | null;
}

export interface Registry {
  models: Map<string, ModelInfo>;
  batchDiscount: number;
  batchAppliesToCache: boolean;
}

export class UnknownModelError extends Error {}

const PROVIDER_API: Record<Provider, ApiName> = { anthropic: "messages", openai: "responses", hf: "chat_completions" };

function prices(d: Record<string, unknown>): Prices {
  const num = (k: string): number => {
    const v = d[k];
    if (typeof v !== "number" || v < 0) throw new Error(`price ${k} must be a non-negative number`);
    return v;
  };
  return { input: num("input"), output: num("output"), cache_read: num("cache_read"), cache_write: num("cache_write"), cache_write_long: num("cache_write_long") };
}

export function parseRegistry(data: unknown): Registry {
  const root = data as { models?: unknown[]; defaults?: Record<string, unknown> };
  if (!root || !Array.isArray(root.models)) throw new Error("registry must have a models list");
  const models = new Map<string, ModelInfo>();
  for (const raw of root.models as Record<string, any>[]) {
    const provider = raw.provider as Provider;
    if (!(provider in PROVIDER_API)) throw new Error(`model ${raw.id}: unknown provider ${provider}`);
    if (raw.api !== PROVIDER_API[provider]) throw new Error(`model ${raw.id}: provider ${provider} uses api ${PROVIDER_API[provider]}`);
    const samp = raw.sampling as Record<string, unknown> | undefined;
    let sampling: Record<string, number> | null = null;
    if (provider === "hf") {
      sampling = {};
      for (const [k, v] of Object.entries(samp ?? {})) {
        if (k === "source") continue;
        if (typeof v !== "number") throw new Error(`model ${raw.id}: sampling.${k} must be a number`);
        sampling[k] = v;
      }
    }
    const info: ModelInfo = {
      id: raw.id,
      apiIds: raw.api_ids ?? [raw.id],
      provider,
      api: raw.api,
      family: raw.family,
      contextWindow: raw.context_window,
      maxOutput: raw.max_output,
      prices: prices(raw.prices),
      longPromptThreshold: raw.long_prompt ? Number(raw.long_prompt.threshold_tokens) : null,
      longPromptPrices: raw.long_prompt ? prices(raw.long_prompt.prices) : null,
      effort: { supported: !!raw.effort?.supported, levels: raw.effort?.levels ?? [], default: raw.effort?.default ?? null },
      thinking: {
        style: raw.thinking?.style,
        allowedTypes: raw.thinking?.allowed_types ?? [],
        display: raw.thinking?.display === true,
      },
      returnedModelIds: raw.returned_model_ids ?? [],
      baseUrl: typeof raw.base_url === "string" ? raw.base_url.replace(/\/+$/, "") : null,
      servedBy: raw.served_by ?? null,
      sampling,
      supportsTools: raw.supports_tools ?? true,
      apiKeyEnv: raw.api_key_env ?? null,
    };
    if (models.has(info.id)) throw new Error(`duplicate model id ${info.id}`);
    models.set(info.id, info);
  }
  const defaults = root.defaults ?? {};
  return {
    models,
    batchDiscount: Number(defaults.batch_discount ?? 0.5),
    batchAppliesToCache: defaults.batch_applies_to_cache === undefined ? true : !!defaults.batch_applies_to_cache,
  };
}

export function loadRegistry(path: string = DEFAULT_REGISTRY_PATH): Registry {
  return parseRegistry(parseYaml(readFileSync(path, "utf8")));
}

let cached: Registry | null = null;
export function defaultRegistry(): Registry {
  cached ??= loadRegistry();
  return cached;
}

/** Look up a model by registry id or by one of its api ids (as spe.registry.Registry.get). */
export function getModel(model: string, reg: Registry = defaultRegistry()): ModelInfo {
  const direct = reg.models.get(model);
  if (direct) return direct;
  for (const info of reg.models.values()) if (info.apiIds.includes(model)) return info;
  throw new UnknownModelError(`${JSON.stringify(model)} is not in spe/models.yaml`);
}

/** The `model` value sent on the wire (router entries carry the `:provider` pin). */
export function requestModel(info: ModelInfo): string {
  if (info.provider === "hf" && info.servedBy && info.servedBy !== "self_hosted") return `${info.apiIds[0]}:${info.servedBy}`;
  return info.id;
}

/** spe.registry.experiment_thinking: the `thinking` value that turns thinking on (Anthropic). */
export function experimentThinking(info: ModelInfo, display: "summarized" | "omitted" = "summarized"): Record<string, unknown> {
  if (info.provider !== "anthropic") throw new Error(`${info.id}: ${info.provider} models take an effort, not \`thinking\``);
  if (info.thinking.allowedTypes.includes("adaptive")) {
    const value: Record<string, unknown> = { type: "adaptive" };
    if (info.thinking.display) value.display = display;
    return value;
  }
  if (info.thinking.style === "budget_tokens") return { type: "enabled", budget_tokens: EXPERIMENT_BUDGET_TOKENS };
  throw new Error(`${info.id}: no way to request thinking (style ${info.thinking.style})`);
}

// ------------------------------------------------------------------ usage

/** spe.registry.UsageRecord, normalised across providers (`input_tokens` is uncached input only). */
export interface UsageRecord {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens: number;
  cache_read_input_tokens: number;
  cache_creation_1h_input_tokens: number;
  reasoning_tokens: number;
}

export function zeroUsage(): UsageRecord {
  return { input_tokens: 0, output_tokens: 0, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, cache_creation_1h_input_tokens: 0, reasoning_tokens: 0 };
}

const int = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? Math.trunc(v) : 0);
const obj = (v: unknown): Record<string, unknown> => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});

/** Anthropic Messages `usage` (UsageRecord.from_api); thinking tokens are read when reported. */
export function usageFromAnthropic(u: unknown): UsageRecord {
  const x = obj(u);
  return {
    input_tokens: int(x.input_tokens),
    output_tokens: int(x.output_tokens),
    cache_creation_input_tokens: int(x.cache_creation_input_tokens),
    cache_read_input_tokens: int(x.cache_read_input_tokens),
    cache_creation_1h_input_tokens: int(obj(x.cache_creation).ephemeral_1h_input_tokens),
    reasoning_tokens: int(obj(x.output_tokens_details).thinking_tokens),
  };
}

/** OpenAI Responses `usage` (UsageRecord.from_openai). */
export function usageFromOpenAI(u: unknown): UsageRecord {
  const x = obj(u);
  const det = obj(x.input_tokens_details);
  const cached = int(det.cached_tokens);
  const written = int(det.cache_write_tokens);
  return {
    input_tokens: Math.max(int(x.input_tokens) - cached - written, 0),
    output_tokens: int(x.output_tokens),
    cache_creation_input_tokens: written,
    cache_read_input_tokens: cached,
    cache_creation_1h_input_tokens: int(obj(det.cache_write_tokens_details).ttl_12h_tokens),
    reasoning_tokens: int(obj(x.output_tokens_details).reasoning_tokens),
  };
}

/** Chat Completions `usage` (UsageRecord.from_chat_completions). */
export function usageFromChat(u: unknown): UsageRecord {
  const x = obj(u);
  const det = obj(x.prompt_tokens_details);
  const cached = int(det.cached_tokens);
  const written = int(det.cache_write_tokens);
  return {
    input_tokens: Math.max(int(x.prompt_tokens) - cached - written, 0),
    output_tokens: int(x.completion_tokens),
    cache_creation_input_tokens: written,
    cache_read_input_tokens: cached,
    cache_creation_1h_input_tokens: 0,
    reasoning_tokens: int(obj(x.completion_tokens_details).reasoning_tokens),
  };
}

/** spe.registry.price_usd (batch is never used by the simulation). */
export function priceUsd(info: ModelInfo, u: UsageRecord, reg: Registry = defaultRegistry(), batch = false): number {
  let p = info.prices;
  const promptTokens = u.input_tokens + u.cache_creation_input_tokens + u.cache_read_input_tokens;
  if (info.longPromptThreshold !== null && promptTokens > info.longPromptThreshold) {
    if (!info.longPromptPrices) throw new Error(`${info.id}: long-prompt threshold without prices`);
    p = info.longPromptPrices;
  }
  const oneHour = Math.min(u.cache_creation_1h_input_tokens, u.cache_creation_input_tokens);
  const fiveMin = u.cache_creation_input_tokens - oneHour;
  let ioCost = u.input_tokens * p.input + u.output_tokens * p.output;
  let cacheCost = u.cache_read_input_tokens * p.cache_read + fiveMin * p.cache_write + oneHour * p.cache_write_long;
  if (batch) {
    ioCost *= reg.batchDiscount;
    if (reg.batchAppliesToCache) cacheCost *= reg.batchDiscount;
  }
  return (ioCost + cacheCost) / PER_MTOK;
}

// ------------------------------------------------------------------ model checks (spe/providers/base.py)

const DATE_SUFFIX = /-(\d{4}-\d{2}-\d{2}|\d{8})$/;

export function modelMatches(info: ModelInfo, returned: string | null | undefined): boolean {
  if (!returned) return false;
  const allowed = new Set([...info.apiIds, ...info.returnedModelIds].map((a) => a.toLowerCase()));
  const r = returned.toLowerCase();
  return allowed.has(r) || allowed.has(r.replace(DATE_SUFFIX, ""));
}

const slug = (name: string | null | undefined): string => (name ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");

export function providerMatches(info: ModelInfo, returned: string | null | undefined): boolean {
  if (info.servedBy === null || info.servedBy === "self_hosted") return true;
  return slug(returned) === slug(info.servedBy);
}

/** Why a response does not count as the requested model's, or null when it does. */
export function mismatchReason(info: ModelInfo, modelReturned: string | null, providerReturned: string | null): string | null {
  if (!modelMatches(info, modelReturned)) return `requested ${info.id} but the response reports model ${JSON.stringify(modelReturned)}`;
  if (info.provider === "hf" && info.servedBy !== null && info.servedBy !== "self_hosted" && !providerMatches(info, providerReturned)) {
    return `${info.id} is pinned to provider ${JSON.stringify(info.servedBy)} but ${JSON.stringify(providerReturned)} answered`;
  }
  return null;
}
