// Request policy per model family: which pi-ai API module, which hand-built Model object,
// which stream options, and which onPayload rewrite. This is where "the wire shape we want"
// is expressed. Two policy modes:
//   pinned  (default)  hand-built Model objects with minimal compat + explicit options
//   catalog            the Model object from pi-ai's bundled catalog (baseUrl swapped to the
//                      mock) driven through streamSimple(), i.e. Pi's defaults
// Environment knobs (read per call so a run script can set them):
//   SPE_CACHE=none|short|long   cacheRetention (default none)
//   SPE_NO_REWRITE=1            disable the onPayload rewrite (OpenAI instructions hoist)
//   SPE_THREADS=1               Anthropic: enable message threads (supportsMessageThreads)
//   SPE_MAX_RETRIES=N           pi-ai retries (default 0)
//   SPE_POLICY=catalog          use the catalog model + streamSimple defaults
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as anthropicApi from "@earendil-works/pi-ai/api/anthropic-messages";
import * as responsesApi from "@earendil-works/pi-ai/api/openai-responses";
import * as completionsApi from "@earendil-works/pi-ai/api/openai-completions";

const piAiDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "../node_modules/@earendil-works/pi-ai");

export const API_OF_FAMILY = { anthropic: "anthropic-messages", openai: "openai-responses", compat: "openai-completions" };
const MODULE_OF_API = { "anthropic-messages": anthropicApi, "openai-responses": responsesApi, "openai-completions": completionsApi };

// Identity: a fixed User-Agent instead of pi's detailed "pi/<version> (<os>; node/<v>; <arch>)".
// Retries: 0 so the recorder/orchestrator owns retry policy (SPE_MAX_RETRIES to test Pi's own).
const MAX_RETRIES = () => Number(process.env.SPE_MAX_RETRIES ?? 0);
const IDENTITY = { userAgent: { custom: "spe-harness/0.1" } };

function catalogModel(file, id) {
  const data = JSON.parse(fs.readFileSync(path.join(piAiDir, "dist/providers/data", file), "utf8"));
  const out = [];
  const walk = (d) => {
    if (Array.isArray(d)) d.forEach(walk);
    else if (d && typeof d === "object") { if (d.id === id && d.type === "chat") out.push(d); Object.values(d).forEach(walk); }
  };
  walk(data);
  if (!out[0]) throw new Error(`no catalog chat model ${id} in ${file}`);
  return structuredClone(out[0]);
}

const COST = {
  "claude-opus-5-5": { input: 4, output: 20, cacheRead: 0.2, cacheWrite: 5 },
  "claude-sonnet-5-5": { input: 2, output: 10, cacheRead: 0.1, cacheWrite: 2.5 },
  "gpt-6-luna": { input: 0.1, output: 0.5, cacheRead: 0.01, cacheWrite: 0.125 },
  // HF router price for the pinned upstream (akashml) from router.huggingface.co/v1/models, not pi's catalog (0.04/1.35)
  "Qwen/Qwen3.8-27B": { input: 0.225, output: 1.98, cacheRead: 0.05, cacheWrite: 0 },
};

// condition: {family, modelId, baseUrl, maxTokens, effort, sampling:{temperature, top_p, top_k}, hfProvider}
export function policyFor(condition, mode = process.env.SPE_POLICY ?? "pinned") {
  const family = condition.family;
  const api = API_OF_FAMILY[family];
  const mod = MODULE_OF_API[api];
  const cacheRetention = process.env.SPE_CACHE ?? "none";
  const maxTokens = condition.maxTokens ?? 4096;
  const effort = condition.effort ?? "medium";
  const costKey = condition.modelId.split(":")[0];

  if (mode === "catalog") {
    const [file, catalogId] = { anthropic: ["anthropic.json", condition.modelId], openai: ["openai.json", condition.modelId], compat: ["huggingface.json", costKey] }[family];
    const model = { ...catalogModel(file, catalogId), id: condition.modelId, baseUrl: condition.baseUrl, ...(condition.contextWindow ? { contextWindow: condition.contextWindow } : {}) };
    // Pi's defaults: streamSimple with a thinking level and nothing else.
    return {
      family, api, model,
      call: (m, ctx, extra) => mod.streamSimple(m, ctx, { reasoning: effort, ...extra }),
    };
  }

  const base = { id: condition.modelId, name: condition.modelId, api, baseUrl: condition.baseUrl, reasoning: true, input: ["text"], cost: COST[costKey] ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: condition.contextWindow ?? 1_000_000, maxTokens };

  if (family === "anthropic") {
    const model = {
      ...base, provider: "anthropic",
      compat: {
        forceAdaptiveThinking: true,
        supportsEagerToolInputStreaming: false, // no eager_input_streaming field on tools ...
        ...(process.env.SPE_THREADS === "1" ? { supportsMessageThreads: true } : {}),
      },
    };
    const options = {
      maxTokens, thinkingEnabled: true, effort, thinkingDisplay: "summarized", toolChoice: "auto",
      cacheRetention, maxRetries: MAX_RETRIES(), identity: IDENTITY,
      headers: { "anthropic-beta": null }, // ... and no fine-grained-tool-streaming beta either
    };
    return { family, api, model, call: (m, ctx, extra) => mod.stream(m, ctx, { ...options, ...extra }) };
  }

  if (family === "openai") {
    const model = { ...base, provider: "openai", contextWindow: 272000, compat: { supportsStrictMode: true } };
    const options = { maxTokens, reasoningEffort: effort, reasoningSummary: "auto", cacheRetention, maxRetries: MAX_RETRIES(), identity: IDENTITY };
    // Pi sends the system prompt as a leading {role:"developer"} input item; our policy wants
    // top-level `instructions`. Hoist it (only the leading developer item, only if it is the
    // initial system prompt).
    const onPayload = process.env.SPE_NO_REWRITE === "1" ? undefined : (payload) => {
      const first = payload.input?.[0];
      if (first && first.role === "developer" && typeof first.content === "string" && payload.instructions === undefined) {
        const { input, ...rest } = payload;
        return { ...rest, instructions: first.content, input: input.slice(1) };
      }
      return undefined;
    };
    return { family, api, model, call: (m, ctx, extra) => mod.stream(m, ctx, { ...options, ...extra, onPayload: chainPayload(onPayload, extra?.onPayload) }) };
  }

  // compat: OpenAI-compatible Chat Completions (HF router now, vLLM/SGLang later)
  const modelId = condition.hfProvider ? `${condition.modelId}:${condition.hfProvider}` : condition.modelId;
  const model = {
    ...base, id: modelId, provider: "huggingface",
    compat: {
      supportsStore: false, // no store:false on a non-OpenAI endpoint
      supportsDeveloperRole: false, // system role
      supportsReasoningEffort: condition.reasoningEffortParam !== false,
      thinkingFormat: "openai",
      supportsStrictMode: false,
      maxTokensField: condition.maxTokensField ?? "max_tokens",
    },
  };
  const s = condition.sampling ?? { temperature: 0.6, top_p: 0.95, top_k: 20 };
  const { temperature, ...rest } = s;
  const options = { maxTokens, temperature, samplingParams: rest, reasoningEffort: condition.reasoningEffortParam === false ? undefined : effort, cacheRetention, maxRetries: MAX_RETRIES(), identity: IDENTITY };
  return { family, api, model, call: (m, ctx, extra) => mod.stream(m, ctx, { ...options, ...extra }) };
}

function chainPayload(a, b) {
  if (!a) return b;
  if (!b) return a;
  return async (p, m) => {
    const p1 = (await a(p, m)) ?? p;
    return (await b(p1, m)) ?? p1;
  };
}
