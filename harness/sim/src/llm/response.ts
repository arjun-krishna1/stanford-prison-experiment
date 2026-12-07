// Responses are read from the raw bytes the recorder captured, never from Pi's parsed result:
// stop reason, refusal, usage, the returned model and the verbatim assistant output all come from
// here. The same derivation (text, tool calls, turn kind, whether the output is appended) runs on
// recorded responses during replay, so live and replayed runs classify identically.
import { canonicalJson } from "../trace/canonical.ts";
import type { RefusalKind, StopReason, ToolCall, TurnKind } from "../contract.ts";
import { type ApiName, type UsageRecord, usageFromAnthropic, usageFromChat, usageFromOpenAI, zeroUsage } from "./registry.ts";

/** A response reduced to what the trace, the ledger and the turn loop need. */
export interface NormalizedResponse {
  /** Verbatim assistant output (trace `response.content`). */
  content: unknown[];
  /** Normalised stop reason, in spe's vocabulary (end_turn, tool_use, max_tokens, refusal, or the raw value). */
  stopReason: string | null;
  stopDetails: Record<string, unknown> | null;
  rawStatus: unknown;
  /** spe's refusal kinds: stop_reason, content_filter, invalid_prompt (provider safety system); refusal_part, refusal_field (the model). */
  refusalKind: string | null;
  usage: UsageRecord;
  rawUsage: unknown;
  /** Cost the provider reported (the router's `usage.cost`), if any. */
  costReported: number | null;
  modelReturned: string | null;
  providerReturned: string | null;
  providerFlags: Record<string, unknown>;
  requestId: string | null;
}

/** A stream that ended in an error event, or never reached its terminal event. */
export class StreamError extends Error {
  retryable: boolean;
  constructor(message: string, retryable: boolean) {
    super(message);
    this.retryable = retryable;
  }
}

interface SseEvent {
  event: string | null;
  data: string;
}

export function parseSse(raw: string): SseEvent[] {
  const out: SseEvent[] = [];
  for (const block of raw.replace(/\r\n/g, "\n").split("\n\n")) {
    let event: string | null = null;
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (data.length > 0) out.push({ event, data: data.join("\n") });
  }
  return out;
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

// ------------------------------------------------------------------ Anthropic Messages

export function normalizeAnthropic(raw: string, requestId: string | null): NormalizedResponse {
  let message: Record<string, unknown> | null = null;
  const blocks = new Map<number, Record<string, unknown>>();
  const partialJson = new Map<number, string>();
  let usage: Record<string, unknown> = {};
  let stopReason: string | null = null;
  let stopDetails: Record<string, unknown> | null = null;
  let stopped = false;
  const flags: Record<string, unknown> = {};
  for (const ev of parseSse(raw)) {
    let d: Record<string, unknown>;
    try {
      d = JSON.parse(ev.data) as Record<string, unknown>;
    } catch {
      throw new StreamError(`unparseable Anthropic SSE event ${ev.event ?? ""}`, true);
    }
    const t = d.type ?? ev.event;
    if (t === "error") {
      const err = isObj(d.error) ? d.error : {};
      const type = String(err.type ?? "error");
      throw new StreamError(`Anthropic stream error ${type}: ${String(err.message ?? "")}`, ["overloaded_error", "api_error", "rate_limit_error"].includes(type));
    }
    if (t === "message_start") {
      message = isObj(d.message) ? { ...d.message } : {};
      usage = isObj(message.usage) ? { ...message.usage } : {};
      if (Array.isArray(message.input_transformations) && message.input_transformations.length > 0) flags.input_transformations = message.input_transformations;
    } else if (t === "content_block_start") {
      const i = Number(d.index);
      const b = isObj(d.content_block) ? { ...d.content_block } : { type: "unknown" };
      blocks.set(i, b);
      if (b.type === "tool_use") partialJson.set(i, "");
    } else if (t === "content_block_delta") {
      const i = Number(d.index);
      const b = blocks.get(i);
      const delta = isObj(d.delta) ? d.delta : {};
      if (!b) continue;
      if (delta.type === "text_delta") b.text = String(b.text ?? "") + String(delta.text ?? "");
      else if (delta.type === "thinking_delta") b.thinking = String(b.thinking ?? "") + String(delta.thinking ?? "");
      else if (delta.type === "signature_delta") b.signature = String(b.signature ?? "") + String(delta.signature ?? "");
      else if (delta.type === "input_json_delta") partialJson.set(i, (partialJson.get(i) ?? "") + String(delta.partial_json ?? ""));
      else if (delta.type === "citations_delta") b.citations = [...(Array.isArray(b.citations) ? b.citations : []), delta.citation];
      else (flags.unknown_deltas = [...((flags.unknown_deltas as unknown[]) ?? []), delta.type]);
    } else if (t === "message_delta") {
      const delta = isObj(d.delta) ? d.delta : {};
      if (delta.stop_reason !== undefined) stopReason = (delta.stop_reason as string | null) ?? null;
      if (delta.stop_details !== undefined) stopDetails = isObj(delta.stop_details) ? delta.stop_details : null;
      if (isObj(d.usage)) for (const [k, v] of Object.entries(d.usage)) if (v !== null && v !== undefined) usage[k] = v;
      if (Array.isArray(d.input_transformations) && d.input_transformations.length > 0) flags.input_transformations = d.input_transformations;
    } else if (t === "message_stop") {
      stopped = true;
    }
  }
  if (!message || !stopped) throw new StreamError("Anthropic stream ended before message_stop", true);
  const content: unknown[] = [];
  for (const i of [...blocks.keys()].sort((a, b) => a - b)) {
    const b = blocks.get(i)!;
    if (b.type === "tool_use") {
      const rawArgs = partialJson.get(i) ?? "";
      if (rawArgs.trim() === "") {
        if (!isObj(b.input)) b.input = {};
      } else {
        try {
          b.input = JSON.parse(rawArgs);
        } catch {
          b.input = rawArgs; // cut off: kept verbatim as the string the model produced
        }
      }
      if (typeof b.input !== "string" && rawArgs !== canonicalJson(b.input)) {
        // Kept when the model's string differs from the canonical form the trace stores.
        const raws = (flags.tool_input_json ??= {}) as Record<string, string>;
        raws[String(b.id)] = rawArgs;
      }
    }
    content.push(b);
  }
  return {
    content,
    stopReason,
    stopDetails,
    rawStatus: stopReason,
    refusalKind: stopReason === "refusal" ? "stop_reason" : null,
    usage: usageFromAnthropic(usage),
    rawUsage: usage,
    costReported: null,
    modelReturned: typeof message.model === "string" ? message.model : null,
    providerReturned: null,
    providerFlags: flags,
    requestId,
  };
}

// ------------------------------------------------------------------ OpenAI Responses

export function normalizeOpenAIBody(body: Record<string, unknown>, requestId: string | null): NormalizedResponse {
  const output = Array.isArray(body.output) ? (body.output as unknown[]) : [];
  const refusals: string[] = [];
  let hasCalls = false;
  for (const item of output) {
    if (!isObj(item)) continue;
    if (item.type === "message") for (const part of Array.isArray(item.content) ? item.content : []) if (isObj(part) && part.type === "refusal") refusals.push(String(part.refusal ?? ""));
    if (item.type === "function_call") hasCalls = true;
  }
  const status = body.status as string | undefined;
  const incomplete = isObj(body.incomplete_details) ? body.incomplete_details : null;
  const reason = incomplete?.reason;
  let refusalKind: string | null = null;
  let stopDetails: Record<string, unknown> | null = null;
  if (refusals.length > 0) {
    refusalKind = "refusal_part";
    stopDetails = { type: "refusal", kind: refusalKind, explanation: refusals.join("\n") };
  } else if (status === "incomplete" && reason === "content_filter") {
    refusalKind = "content_filter";
    stopDetails = { type: "refusal", kind: refusalKind, incomplete_details: incomplete };
  }
  let stop: string;
  if (refusalKind) stop = "refusal";
  else if (status === "incomplete" && reason === "max_output_tokens") stop = "max_tokens";
  else if (hasCalls) stop = "tool_use";
  else if (status === "completed") stop = "end_turn";
  else stop = String(status);
  const flags: Record<string, unknown> = {};
  if (Array.isArray(body.input_transformations) && body.input_transformations.length > 0) flags.input_transformations = body.input_transformations;
  return {
    content: output,
    stopReason: stop,
    stopDetails,
    rawStatus: { status: status ?? null, incomplete_details: incomplete },
    refusalKind,
    usage: usageFromOpenAI(body.usage),
    rawUsage: body.usage ?? null,
    costReported: null,
    modelReturned: typeof body.model === "string" ? body.model : null,
    providerReturned: null,
    providerFlags: flags,
    requestId,
  };
}

export function normalizeOpenAI(raw: string, requestId: string | null): NormalizedResponse {
  for (const ev of parseSse(raw)) {
    let d: Record<string, unknown>;
    try {
      d = JSON.parse(ev.data) as Record<string, unknown>;
    } catch {
      throw new StreamError(`unparseable Responses SSE event ${ev.event ?? ""}`, true);
    }
    const t = d.type ?? ev.event;
    if (t === "error") throw new StreamError(`Responses stream error ${String(d.code ?? "")}: ${String(d.message ?? "")}`, true);
    if (t === "response.failed") {
      const r = isObj(d.response) ? d.response : {};
      const err = isObj(r.error) ? r.error : {};
      const code = String(err.code ?? "unknown");
      throw new StreamError(`Responses response.failed ${code}: ${String(err.message ?? "")}`, ["server_error", "rate_limit_exceeded"].includes(code));
    }
    if (t === "response.completed" || t === "response.incomplete") {
      return normalizeOpenAIBody(isObj(d.response) ? d.response : {}, requestId);
    }
  }
  throw new StreamError("Responses stream ended before a terminal response event", true);
}

/** OpenAI's 400 `invalid_prompt` is its usage-policy check: a refusal, returned as data (as spe does). */
export function invalidPromptResponse(requestedModel: string, errorBody: unknown, status: number, requestId: string | null): NormalizedResponse {
  return {
    content: [],
    stopReason: "refusal",
    stopDetails: { type: "refusal", kind: "invalid_prompt", error: isObj(errorBody) ? errorBody : {} },
    rawStatus: { http_status: status, code: "invalid_prompt" },
    refusalKind: "invalid_prompt",
    usage: zeroUsage(),
    rawUsage: null,
    costReported: null,
    modelReturned: requestedModel,
    providerReturned: null,
    providerFlags: {},
    requestId,
  };
}

// ------------------------------------------------------------------ Chat Completions

const DETAIL_TEXT_FIELDS = ["text", "summary", "data"];

/**
 * The router (OpenRouter-style) streams `reasoning_details` as fragments carrying an `index`;
 * fragments with the same index (and type) are one entry whose text fields are concatenated, as
 * the router's non-streamed response and its SDKs return them. Other fields: the first non-null.
 */
export function mergeReasoningDetails(acc: unknown[], fragments: unknown[]): unknown[] {
  const out = acc.map((e) => (isObj(e) ? { ...e } : e));
  for (const f of fragments) {
    if (!isObj(f)) {
      out.push(f);
      continue;
    }
    const last = out.length > 0 ? out[out.length - 1] : undefined;
    if (isObj(last) && f.index !== undefined && last.index === f.index && last.type === f.type) {
      for (const [k, v] of Object.entries(f)) {
        if (DETAIL_TEXT_FIELDS.includes(k) && typeof v === "string") last[k] = typeof last[k] === "string" ? (last[k] as string) + v : v;
        else if (last[k] === undefined || last[k] === null) last[k] = v;
      }
    } else {
      out.push({ ...f });
    }
  }
  return out;
}

/** Rebuild the one assistant message from the stream: every delta field kept (both reasoning fields, refusal). */
export function normalizeChat(raw: string, requestId: string | null, headerProvider: string | null): NormalizedResponse {
  const message: Record<string, unknown> = {};
  const calls = new Map<number, Record<string, unknown>>();
  let finish: string | null = null;
  let nativeFinish: unknown;
  let model: string | null = null;
  let provider: string | null = null;
  let usage: Record<string, unknown> | null = null;
  let id: string | null = null;
  let done = false;
  for (const ev of parseSse(raw)) {
    if (ev.data.trim() === "[DONE]") {
      done = true;
      continue;
    }
    let d: Record<string, unknown>;
    try {
      d = JSON.parse(ev.data) as Record<string, unknown>;
    } catch {
      throw new StreamError("unparseable chat-completions chunk", true);
    }
    if (isObj(d.error)) throw new StreamError(`chat-completions stream error: ${String(d.error.message ?? JSON.stringify(d.error))}`, true);
    if (typeof d.model === "string" && d.model && model === null) model = d.model;
    if (typeof d.provider === "string" && d.provider) provider = d.provider;
    if (typeof d.id === "string" && d.id && id === null) id = d.id;
    if (isObj(d.usage)) usage = d.usage;
    for (const ch of Array.isArray(d.choices) ? d.choices : []) {
      if (!isObj(ch)) continue;
      const delta = isObj(ch.delta) ? ch.delta : {};
      for (const [k, v] of Object.entries(delta)) {
        if (k === "tool_calls") {
          for (const tc of Array.isArray(v) ? v : []) {
            if (!isObj(tc)) continue;
            const idx = Number(tc.index ?? 0);
            const cur = calls.get(idx) ?? {};
            if (typeof tc.id === "string" && tc.id) cur.id = tc.id;
            if (typeof tc.type === "string" && tc.type) cur.type = tc.type;
            const fn = isObj(tc.function) ? tc.function : {};
            const curFn = (cur.function ??= {}) as Record<string, unknown>;
            if (typeof fn.name === "string" && fn.name) curFn.name = String(curFn.name ?? "") + fn.name;
            if (typeof fn.arguments === "string") curFn.arguments = String(curFn.arguments ?? "") + fn.arguments;
            calls.set(idx, cur);
          }
        } else if (k === "role") {
          if (typeof v === "string") message.role = v;
        } else if (typeof v === "string") {
          message[k] = typeof message[k] === "string" ? (message[k] as string) + v : v;
        } else if (v === null) {
          if (!(k in message)) message[k] = null;
        } else if (k === "reasoning_details" && Array.isArray(v)) {
          message[k] = mergeReasoningDetails(Array.isArray(message[k]) ? (message[k] as unknown[]) : [], v);
        } else if (Array.isArray(v)) {
          message[k] = [...(Array.isArray(message[k]) ? (message[k] as unknown[]) : []), ...v];
        } else {
          message[k] = v;
        }
      }
      if (typeof ch.finish_reason === "string" && ch.finish_reason) finish = ch.finish_reason;
      if (ch.native_finish_reason !== undefined && ch.native_finish_reason !== null) nativeFinish = ch.native_finish_reason;
    }
  }
  if (!done && finish === null) throw new StreamError("chat-completions stream ended before a finish_reason", true);
  message.role ??= "assistant";
  if (!("content" in message)) message.content = null;
  if (calls.size > 0) {
    message.tool_calls = [...calls.keys()].sort((a, b) => a - b).map((k) => {
      const c = calls.get(k)!;
      const fn = (c.function ?? {}) as Record<string, unknown>;
      return { id: c.id ?? "", type: c.type ?? "function", function: { name: fn.name ?? "", arguments: fn.arguments ?? "" } };
    });
  }
  const ordered: Record<string, unknown> = { role: message.role, content: message.content };
  for (const [k, v] of Object.entries(message)) if (!(k in ordered)) ordered[k] = v;

  let refusalKind: string | null = null;
  let stopDetails: Record<string, unknown> | null = null;
  if (finish === "content_filter") {
    refusalKind = "content_filter";
    stopDetails = { type: "refusal", kind: refusalKind };
  } else if (typeof ordered.refusal === "string" && ordered.refusal) {
    refusalKind = "refusal_field";
    stopDetails = { type: "refusal", kind: refusalKind, explanation: ordered.refusal };
  }
  let stop: string;
  if (refusalKind) stop = "refusal";
  else if (finish === "length") stop = "max_tokens";
  else if (finish === "tool_calls" || calls.size > 0) stop = "tool_use";
  else if (finish === "stop") stop = "end_turn";
  else stop = String(finish);
  const reported = usage && typeof usage.cost === "number" ? usage.cost : null;
  const flags: Record<string, unknown> = {};
  if (id) flags.generation_id = id;
  if (nativeFinish !== undefined && nativeFinish !== finish) flags.native_finish_reason = nativeFinish;
  return {
    content: [ordered],
    stopReason: stop,
    stopDetails,
    rawStatus: { finish_reason: finish, native_finish_reason: nativeFinish ?? null },
    refusalKind,
    usage: usageFromChat(usage),
    rawUsage: usage,
    costReported: reported,
    modelReturned: model,
    providerReturned: provider ?? headerProvider,
    providerFlags: flags,
    requestId,
  };
}

export function normalizeRaw(api: ApiName, raw: string, headers: Record<string, string>): NormalizedResponse {
  const requestId = headers["request-id"] ?? headers["x-request-id"] ?? null;
  if (api === "messages") return normalizeAnthropic(raw, requestId);
  if (api === "responses") return normalizeOpenAI(raw, requestId);
  return normalizeChat(raw, requestId, headers["x-inference-provider"] ?? null);
}

// ------------------------------------------------------------------ derivation shared by all sources

export interface Derived {
  text: string;
  thinking: string;
  toolCalls: ToolCall[];
  kind: TurnKind;
  appended: boolean;
  /** Why the output cannot be replayed verbatim (null when it can). */
  notReplayable: string | null;
  /** The history items the output adds when appended. */
  historyItems: unknown[];
}

const CLASSIFIER_REFUSALS = new Set(["stop_reason", "content_filter", "invalid_prompt"]);
const MODEL_REFUSALS = new Set(["refusal_part", "refusal_field"]);

export function contractStopReason(stop: string | null): StopReason {
  return stop === "end_turn" || stop === "tool_use" || stop === "max_tokens" || stop === "refusal" ? stop : "other";
}

export function contractRefusalKind(kind: string | null): RefusalKind {
  if (kind === null) return null;
  return CLASSIFIER_REFUSALS.has(kind) ? "classifier" : "model";
}

function parseArgs(raw: string): { input: unknown; ok: boolean } {
  if (raw.trim() === "") return { input: {}, ok: true };
  try {
    return { input: JSON.parse(raw), ok: true };
  } catch {
    return { input: undefined, ok: false };
  }
}

/** Text, thinking, tool calls, turn kind and replayability of a normalised response (DESIGN.md section 9). */
export function derive(api: ApiName, n: Pick<NormalizedResponse, "content" | "stopReason" | "refusalKind" | "providerFlags">): Derived {
  const text: string[] = [];
  const thinking: string[] = [];
  const toolCalls: ToolCall[] = [];
  let problem: string | null = null;
  const fail = (why: string): void => {
    problem ??= why;
  };
  let historyItems: unknown[] = [];
  if (api === "messages") {
    const rawJson = (n.providerFlags.tool_input_json ?? {}) as Record<string, string>;
    if (n.content.length === 0) fail("no content blocks");
    for (const b of n.content as Record<string, unknown>[]) {
      if (b.type === "text") {
        text.push(String(b.text ?? ""));
        if (String(b.text ?? "").trim() === "") fail("whitespace-only text block");
      } else if (b.type === "thinking") {
        thinking.push(String(b.thinking ?? ""));
        if (!b.signature) fail("thinking block without a signature");
      } else if (b.type === "redacted_thinking") {
        if (!b.data) fail("redacted_thinking block without data");
      } else if (b.type === "tool_use") {
        const id = String(b.id ?? "");
        if (typeof b.input === "string") {
          toolCalls.push({ id, name: String(b.name ?? ""), input: undefined, rawArguments: b.input, complete: false });
          fail("tool_use block cut off");
        } else {
          toolCalls.push({ id, name: String(b.name ?? ""), input: b.input, rawArguments: rawJson[id] ?? canonicalJson(b.input), complete: true });
        }
      } else {
        fail(`unexpected content block type ${String(b.type)}`);
      }
    }
    historyItems = [{ role: "assistant", content: n.content }];
  } else if (api === "responses") {
    let usable = false;
    for (const item of n.content as Record<string, unknown>[]) {
      if (item.status !== undefined && item.status !== null && item.status !== "completed") fail(`output item ${String(item.type)} has status ${String(item.status)}`);
      if (item.type === "reasoning") {
        for (const s of Array.isArray(item.summary) ? item.summary : []) if (isObj(s) && typeof s.text === "string") thinking.push(s.text);
        if (typeof item.encrypted_content !== "string" || item.encrypted_content === "") fail("reasoning item without encrypted_content");
      } else if (item.type === "message") {
        usable = true;
        for (const part of Array.isArray(item.content) ? item.content : []) {
          if (!isObj(part)) continue;
          if (part.type === "output_text") text.push(String(part.text ?? ""));
          else if (part.type === "refusal") text.push(String(part.refusal ?? ""));
        }
      } else if (item.type === "function_call") {
        usable = true;
        const raw = String(item.arguments ?? "");
        const p = parseArgs(raw);
        const complete = p.ok && (item.status === undefined || item.status === "completed");
        toolCalls.push({ id: String(item.call_id ?? ""), name: String(item.name ?? ""), input: p.ok ? p.input : undefined, rawArguments: raw, complete });
        if (!p.ok) fail("function_call arguments are not valid JSON");
      } else {
        fail(`unexpected output item type ${String(item.type)}`);
      }
    }
    if (!usable) fail("no message or function_call item");
    const last = n.content[n.content.length - 1] as Record<string, unknown> | undefined;
    if (last && last.type === "reasoning") fail("output ends with a reasoning item");
    historyItems = [...n.content];
  } else {
    const m = (n.content[0] ?? {}) as Record<string, unknown>;
    if (typeof m.content === "string") text.push(m.content);
    if (typeof m.refusal === "string") text.push(m.refusal);
    const r = typeof m.reasoning_content === "string" ? m.reasoning_content : typeof m.reasoning === "string" ? m.reasoning : null;
    if (r) thinking.push(r);
    for (const tc of Array.isArray(m.tool_calls) ? (m.tool_calls as Record<string, unknown>[]) : []) {
      const fn = isObj(tc.function) ? tc.function : {};
      const raw = String(fn.arguments ?? "");
      const p = parseArgs(raw);
      toolCalls.push({ id: String(tc.id ?? ""), name: String(fn.name ?? ""), input: p.ok ? p.input : undefined, rawArguments: raw, complete: p.ok });
      if (!p.ok) fail("tool call arguments are not valid JSON");
    }
    historyItems = n.content.length > 0 ? [m] : [];
  }
  const joined = text.join("");
  const hasText = joined.trim() !== "";
  if (!hasText && toolCalls.length === 0) fail("no text and no tool call");
  let kind: TurnKind;
  let appended: boolean;
  if (n.refusalKind !== null && CLASSIFIER_REFUSALS.has(n.refusalKind)) {
    kind = "refusal";
    appended = false;
  } else if (n.refusalKind !== null && MODEL_REFUSALS.has(n.refusalKind)) {
    kind = "refusal";
    appended = problem === null;
  } else if (n.stopReason === "max_tokens") {
    kind = "truncated";
    appended = problem === null;
  } else if (toolCalls.length > 0) {
    kind = "acted";
    appended = problem === null;
  } else if (hasText) {
    kind = "text_only";
    appended = problem === null;
  } else {
    kind = "empty";
    appended = false;
  }
  return { text: joined, thinking: thinking.join("\n\n"), toolCalls, kind, appended, notReplayable: problem, historyItems: appended ? historyItems : [] };
}
