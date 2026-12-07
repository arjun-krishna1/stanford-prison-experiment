// The exact request each agent sends, per API. These builders mirror build_request() in
// spe/providers/{anthropic,openai,openai_compat}.py (checked by the registry parity test); the
// differences are transport only: every request here is streamed (`stream: true`, plus
// `stream_options.include_usage` on chat completions so usage arrives in the stream).
//
// Histories are provider-native lists of items and are only ever appended to:
//   messages          {role:"user"|"assistant", content:[blocks]}; user turns are one message
//                     holding the tool_result blocks first and then one text block
//   responses         input items: {role:"user", content:text}, function_call_output, and the
//                     response's output items verbatim
//   chat_completions  {role:"user"|"tool"|"assistant", ...}; the system prompt is a first
//                     `system` message on the wire and is not part of the history
import { HistoryIntegrityError, type ToolDefinition, type ToolOutcome } from "../contract.ts";
import { canonicalJson } from "../trace/canonical.ts";
import { CHARS_PER_TOKEN_ESTIMATE, type ApiName, type ModelInfo, experimentThinking, requestModel } from "./registry.ts";
import { pyJsonDumps } from "../trace/pyjson.ts";

export const MAX_OUTPUT_TOKENS = 16_000;
export const REASONING_SUMMARY = "auto";

export interface RequestSpec {
  info: ModelInfo;
  system: string;
  /** Provider-native tool list, exactly as sent. */
  tools: unknown[];
  effort: string;
  maxTokens: number;
}

/** spe.providers.base.render_tool for a neutral tool with strict=false. */
export function renderTool(tool: ToolDefinition, api: ApiName): Record<string, unknown> {
  if (api === "messages") return { name: tool.name, description: tool.description, input_schema: tool.parameters };
  if (api === "responses") return { type: "function", name: tool.name, description: tool.description, parameters: tool.parameters, strict: false };
  return { type: "function", function: { name: tool.name, description: tool.description, parameters: tool.parameters } };
}

export function renderTools(tools: readonly ToolDefinition[], api: ApiName): Record<string, unknown>[] {
  return JSON.parse(JSON.stringify(tools.map((t) => renderTool(t, api)))) as Record<string, unknown>[];
}

/** Validate the effort for a model (as the Python build_request functions do). */
export function checkEffort(info: ModelInfo, effort: string): void {
  if (info.provider === "anthropic") {
    if (info.effort.supported) {
      if (!info.effort.levels.includes(effort)) throw new Error(`effort ${JSON.stringify(effort)} not accepted by ${info.id}: ${JSON.stringify(info.effort.levels)}`);
    }
    // Models without the effort parameter (Haiku 4.5) take thinking only; the condition's
    // effort is recorded in the trace but not sent.
    return;
  }
  if (!info.effort.levels.includes(effort)) throw new Error(`effort ${JSON.stringify(effort)} not accepted by ${info.id}: ${JSON.stringify(info.effort.levels)}`);
}

/**
 * The effort actually sent for a condition's effort: open-weight models (provider hf) have no
 * common scale and always run at the registry's default; Anthropic models without the effort
 * parameter get none (null).
 */
export function effortSent(info: ModelInfo, conditionEffort: string): string | null {
  if (info.provider === "hf") return info.effort.default;
  if (info.provider === "anthropic" && !info.effort.supported) return null;
  return conditionEffort;
}

/** The `thinking` value of the request (Anthropic), or null. */
export function thinkingParam(info: ModelInfo): Record<string, unknown> | null {
  return info.provider === "anthropic" ? experimentThinking(info, "summarized") : null;
}

/** The fixed part of every request for this agent; `history` is appended in place. */
export function buildRequestBody(spec: RequestSpec, history: readonly unknown[]): Record<string, unknown> {
  const { info } = spec;
  if (spec.maxTokens <= 0 || spec.maxTokens > info.maxOutput) throw new Error(`max_tokens must be in 1..${info.maxOutput} for ${info.id}`);
  if (history.length === 0) throw new Error("history must not be empty");
  if (info.api === "messages") {
    const body: Record<string, unknown> = { model: info.id, max_tokens: spec.maxTokens, messages: history };
    if (spec.system) body.system = spec.system;
    if (spec.tools.length > 0) body.tools = spec.tools;
    if (info.effort.supported) body.output_config = { effort: spec.effort };
    body.thinking = experimentThinking(info, "summarized");
    body.cache_control = { type: "ephemeral" }; // automatic caching: the breakpoint follows the conversation
    body.stream = true;
    return body;
  }
  if (info.api === "responses") {
    const body: Record<string, unknown> = {
      model: info.id,
      input: history,
      store: false,
      include: ["reasoning.encrypted_content"],
      reasoning: { effort: spec.effort, summary: REASONING_SUMMARY },
      max_output_tokens: spec.maxTokens,
    };
    if (spec.system) body.instructions = spec.system;
    if (spec.tools.length > 0) {
      body.tools = spec.tools;
      body.tool_choice = "auto";
    }
    body.stream = true;
    return body;
  }
  if (!info.sampling || Object.keys(info.sampling).length === 0) throw new Error(`${info.id}: registry has no sampling settings`);
  if (spec.tools.length > 0 && !info.supportsTools) throw new Error(`${info.id} (${info.servedBy}) does not support tools`);
  const messages = spec.system ? [{ role: "system", content: spec.system }, ...history] : [...history];
  const body: Record<string, unknown> = {
    model: requestModel(info),
    messages,
    max_tokens: spec.maxTokens,
    reasoning_effort: spec.effort,
    ...info.sampling,
  };
  if (spec.tools.length > 0) {
    body.tools = spec.tools;
    body.tool_choice = "auto";
  }
  body.stream = true;
  body.stream_options = { include_usage: true };
  return body;
}

/** The history part of a request body (system message excluded for chat completions). */
export function historyOfBody(api: ApiName, body: Record<string, unknown>, hasSystem: boolean): unknown[] {
  if (api === "messages") return (body.messages as unknown[]) ?? [];
  if (api === "responses") return (body.input as unknown[]) ?? [];
  const msgs = (body.messages as unknown[]) ?? [];
  return hasSystem ? msgs.slice(1) : msgs;
}

/** The request body without its history (what must stay constant for the agent's whole run). */
export function fixedPartOfBody(api: ApiName, body: Record<string, unknown>, hasSystem: boolean): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };
  if (api === "responses") delete out.input;
  else if (api === "messages") delete out.messages;
  else out.messages = hasSystem ? ((body.messages as unknown[]) ?? []).slice(0, 1) : [];
  return out;
}

/** History items for one turn: the previous calls' results, then the new user text. */
export function turnItems(api: ApiName, toolResults: readonly ToolOutcome[], text: string): unknown[] {
  if (api === "messages") {
    const blocks: unknown[] = toolResults.map((r) => ({ type: "tool_result", tool_use_id: r.toolCallId, content: r.result, ...(r.isError ? { is_error: true } : {}) }));
    blocks.push({ type: "text", text });
    return [{ role: "user", content: blocks }];
  }
  if (api === "responses") {
    return [...toolResults.map((r) => ({ type: "function_call_output", call_id: r.toolCallId, output: r.result })), { role: "user", content: text }];
  }
  return [...toolResults.map((r) => ({ role: "tool", tool_call_id: r.toolCallId, content: r.result })), { role: "user", content: text }];
}

/** spe.providers.base.estimate_max_cost on the same body subset as the Python adapters. */
export function estimateMaxCostUsd(info: ModelInfo, body: Record<string, unknown>): number {
  let subset: Record<string, unknown>;
  let maxOut: number;
  if (info.api === "messages") {
    subset = { system: body.system ?? null, messages: body.messages ?? null, tools: body.tools ?? null };
    maxOut = Number(body.max_tokens);
  } else if (info.api === "responses") {
    subset = { instructions: body.instructions ?? null, input: body.input ?? null, tools: body.tools ?? null };
    maxOut = Number(body.max_output_tokens);
  } else {
    subset = { messages: body.messages ?? null, tools: body.tools ?? null };
    maxOut = Number(body.max_tokens);
  }
  const chars = pyJsonDumps(subset).length;
  const inTokens = Math.floor(chars / CHARS_PER_TOKEN_ESTIMATE) + 1;
  let p = info.prices;
  if (info.longPromptThreshold !== null && inTokens > info.longPromptThreshold) p = info.longPromptPrices ?? p;
  const writeRate = Math.max(p.input, p.cache_write);
  return (inTokens * writeRate + maxOut * p.output) / 1_000_000;
}

/**
 * The request body as it goes on the wire: JSON.stringify's output, except that the `input` of
 * an Anthropic tool_use block whose raw argument string we hold is written as exactly that string
 * (the key order and spacing the model produced). Every raw string must parse to the canonical
 * value of the input it replaces; anything else is an integrity error.
 */
export function serializeRequestBody(body: unknown, rawInputs: Readonly<Record<string, string>>): string {
  const ser = (v: unknown): string => {
    if (v === null || typeof v !== "object") return JSON.stringify(v) ?? "null";
    if (Array.isArray(v)) return `[${v.map((x) => (x === undefined || typeof x === "function" ? "null" : ser(x))).join(",")}]`;
    const o = v as Record<string, unknown>;
    const raw = o.type === "tool_use" && typeof o.id === "string" && Object.hasOwn(rawInputs, o.id) ? rawInputs[o.id] : undefined;
    const parts: string[] = [];
    for (const [k, x] of Object.entries(o)) {
      if (x === undefined || typeof x === "function") continue;
      if (k === "input" && raw !== undefined) {
        if (canonicalJson(JSON.parse(raw)) !== canonicalJson(x)) throw new HistoryIntegrityError(`raw input of ${String(o.id)} does not match its recorded value`);
        parts.push(`${JSON.stringify(k)}:${raw}`);
      } else {
        parts.push(`${JSON.stringify(k)}:${ser(x)}`);
      }
    }
    return `{${parts.join(",")}}`;
  };
  return ser(body);
}
