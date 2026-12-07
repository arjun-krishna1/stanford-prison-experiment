// The only module that imports pi-ai. It builds Pi Model objects by hand from the registry (never
// Pi's catalogue), calls `stream()` (never `streamSimple`) with `maxRetries: 0`, no `sessionId`,
// a fixed User-Agent and our recorder as `fetch`, and replaces Pi's payload with the request we
// built. Pi's own rendering of the history is therefore never sent: the payload hook installs the
// verbatim history (raw tool-call argument strings, both reasoning fields, the `caller` field of
// Anthropic tool calls, OpenAI `logprobs`, refusal parts), and the recorder checks the bytes.
import { normalizeContext } from "@earendil-works/pi-ai";
import type { Api, AssistantMessage, Context, Model, Tool } from "@earendil-works/pi-ai";
import { stream as anthropicStream } from "@earendil-works/pi-ai/api/anthropic-messages";
import { stream as completionsStream } from "@earendil-works/pi-ai/api/openai-completions";
import { stream as responsesStream } from "@earendil-works/pi-ai/api/openai-responses";
import type { ToolDefinition } from "../contract.ts";
import { type ModelInfo, requestModel } from "./registry.ts";

export const USER_AGENT = "spe-sim/0.1";
/** The API version the Python wrapper's SDK (anthropic 2.x) sends; set explicitly so both harnesses match. */
export const ANTHROPIC_API_VERSION = "2026-10-21";
export const OPENAI_PLACEHOLDER_KEY = "sk-proxy-injected";
export const ROUTER_PLACEHOLDER_KEY = "proxy-injected";

export const DEFAULT_BASE_URLS = {
  anthropic: "https://api.anthropic.com",
  openai: "https://api.openai.com/v1",
} as const;

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

/** A hand-pinned Pi Model for one registry entry. */
export function piModel(info: ModelInfo, baseUrl: string): Model<Api> {
  const common = {
    name: info.id,
    baseUrl,
    reasoning: true,
    input: ["text" as const],
    cost: ZERO_COST, // cost is computed from the registry, never by Pi
    contextWindow: info.contextWindow,
    maxTokens: info.maxOutput,
  };
  if (info.api === "messages") {
    return {
      ...common,
      id: info.id,
      api: "anthropic-messages",
      provider: "anthropic",
      compat: { forceAdaptiveThinking: true, supportsEagerToolInputStreaming: false, supportsMessageThreads: false },
    } as Model<Api>;
  }
  if (info.api === "responses") {
    return { ...common, id: info.id, api: "openai-responses", provider: "openai", compat: { supportsStrictMode: true } } as Model<Api>;
  }
  return {
    ...common,
    id: requestModel(info),
    api: "openai-completions",
    provider: "huggingface",
    compat: { supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: true, thinkingFormat: "openai", supportsStrictMode: false, maxTokensField: "max_tokens" },
  } as Model<Api>;
}

export interface PiCallOptions {
  info: ModelInfo;
  baseUrl: string;
  apiKey: string;
  system: string;
  tools: readonly ToolDefinition[];
  /** Text of the last user turn (Pi needs a non-empty context; its rendering is replaced). */
  lastUserText: string;
  body: Record<string, unknown>;
  fetch: typeof fetch;
  maxTokens: number;
  /** Receives Pi's own payload before it is replaced (diagnostics only). */
  onPiPayload?: (payload: unknown) => void;
}

/** Run one Pi request and wait for it to end. Pi's parsed result is returned for diagnostics only. */
export async function piCall(o: PiCallOptions): Promise<AssistantMessage> {
  const model = piModel(o.info, o.baseUrl);
  const tools: Tool[] = o.tools.map((t) => ({ name: t.name, description: t.description, parameters: t.parameters }));
  const ctx: Context = { systemPrompt: o.system, tools, messages: [{ role: "user", content: o.lastUserText, timestamp: 0 }] };
  const onPayload = (payload: unknown): unknown => {
    o.onPiPayload?.(payload);
    return JSON.parse(JSON.stringify(o.body)) as unknown;
  };
  const common = {
    apiKey: o.apiKey,
    fetch: o.fetch,
    maxRetries: 0,
    identity: { userAgent: { custom: USER_AGENT } },
    cacheRetention: "none" as const,
    maxTokens: o.maxTokens,
    onPayload,
  };
  const context = normalizeContext(ctx);
  if (o.info.api === "messages") {
    const s = anthropicStream(model as Model<"anthropic-messages">, context, {
      ...common,
      headers: { "anthropic-beta": null, "anthropic-version": ANTHROPIC_API_VERSION },
      thinkingEnabled: true,
    });
    return s.result();
  }
  if (o.info.api === "responses") {
    const s = responsesStream(model as Model<"openai-responses">, context, common);
    return s.result();
  }
  const s = completionsStream(model as Model<"openai-completions">, context, common);
  return s.result();
}
