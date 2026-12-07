// One agent's conversation with one model, shared by the three model sources. The session owns
// the provider-native history and the trace events; a Transport (live, replay or scripted) only
// turns a request into a normalised response.
//
// History bookkeeping. `sent` is the full history of the agent's previous request; `committed` is
// what the next request starts from (`sent` plus the previous response's items when they were
// appended). A call sends `committed + turnItems`, and records `messages_appended` = everything
// after `sent`, so the concatenation of `messages_appended` over an agent's `model_call` events is
// exactly the history of its latest request (docs/TRACES.md).
import {
  type AgentSession,
  type AgentSpec,
  ApiCallError,
  type CallResult,
  ModelMismatchError,
  ReplayDivergenceError,
  type ToolDefinition,
  type ToolOutcome,
  type TraceWriter,
  type TurnInput,
  type Usage,
} from "../contract.ts";
import { canonicalJson, historySha256, plainCopy } from "../trace/canonical.ts";
import { type ModelInfo, type UsageRecord, mismatchReason } from "./registry.ts";
import { type RequestSpec, buildRequestBody, effortSent, thinkingParam, turnItems } from "./request.ts";
import { type NormalizedResponse, contractRefusalKind, contractStopReason, derive } from "./response.ts";

export interface SessionState {
  committed: unknown[];
  sent: unknown[];
  /** `model_call` events written so far for this agent (the next `call_index`). */
  calls: number;
  /** Tool-call ids of the previous response if it was appended, else null. */
  pendingToolCallIds: string[] | null;
  /**
   * Set after a call that failed for good: its turn items are already in the history (and in the
   * trace), so the next call must carry the same items and resends the same history.
   */
  resend: unknown[] | null;
  /**
   * Anthropic: the model's own argument bytes for each appended tool_use whose raw string differs
   * from the canonical serialisation of its `input` (spliced back in on the wire).
   */
  rawInputs: Record<string, string>;
}

export function initialState(): SessionState {
  return { committed: [], sent: [], calls: 0, pendingToolCallIds: null, resend: null, rawInputs: {} };
}

export interface OutgoingRequest {
  purpose: "call" | "probe";
  /** call_index of this call, or for a probe the index of the call it forks from. */
  callIndex: number;
  body: Record<string, unknown>;
  history: unknown[];
  previousHistory: unknown[];
  registered: unknown[];
  lastUserText: string;
  /** This turn's own items (tool results and user text). */
  turn: unknown[];
  /** Anthropic tool_use id -> the model's raw input string, for the wire serialisation. */
  rawInputs: Readonly<Record<string, string>>;
  /** Probe question (probes only). */
  question?: string;
}

export interface Exchange {
  normalized: NormalizedResponse;
  costUsd: number;
  latencySeconds: number;
  /** Extra provider flags for the trace (e.g. where a replayed response came from). */
  extraFlags?: Record<string, unknown>;
}

export interface Transport {
  send(req: OutgoingRequest): Promise<Exchange>;
}

/** Thrown by a transport that has no response for this request but can hand over to another. */
export class TransportExhausted extends Error {
  /** True when the trace holds this request as a failed call (its items are already recorded). */
  readonly consumedFailedCall: boolean;
  constructor(message: string, consumedFailedCall: boolean) {
    super(message);
    this.consumedFailedCall = consumedFailedCall;
  }
}

export interface SessionOptions {
  init: { agent: AgentSpec; system: string; tools: ToolDefinition[]; effort: string; maxOutputTokens: number };
  info: ModelInfo;
  spec: RequestSpec;
  writer: TraceWriter | null;
  transport: Transport;
  /** Write trace events (false while a resumed run is being replayed). */
  emit: boolean;
  state?: SessionState;
  /** Called when the transport is exhausted; returns the transport to continue with (resume). */
  continuation?: (session: CoreSession) => Promise<Transport>;
}

export function toContractUsage(u: UsageRecord): Usage {
  return {
    inputTokens: u.input_tokens,
    outputTokens: u.output_tokens,
    cacheReadTokens: u.cache_read_input_tokens,
    cacheWriteTokens: u.cache_creation_input_tokens,
    reasoningTokens: u.reasoning_tokens,
  };
}

function traceUsage(u: UsageRecord): Record<string, number> {
  return {
    input_tokens: u.input_tokens,
    output_tokens: u.output_tokens,
    cache_creation_input_tokens: u.cache_creation_input_tokens,
    cache_read_input_tokens: u.cache_read_input_tokens,
    cache_creation_1h_input_tokens: u.cache_creation_1h_input_tokens,
    reasoning_tokens: u.reasoning_tokens,
  };
}

export function traceResponse(n: NormalizedResponse): Record<string, unknown> {
  return { content: n.content, stop_reason: n.stopReason, stop_details: n.stopDetails, raw_status: n.rawStatus ?? null, refusal_kind: n.refusalKind };
}

export class CoreSession implements AgentSession {
  readonly agentId: string;
  readonly model: string;
  readonly info: ModelInfo;
  readonly spec: RequestSpec;
  private readonly opts: SessionOptions;
  private transport: Transport;
  private emit: boolean;
  state: SessionState;

  constructor(opts: SessionOptions) {
    this.opts = opts;
    this.agentId = opts.init.agent.id;
    this.model = opts.info.id;
    this.info = opts.info;
    this.spec = opts.spec;
    this.transport = opts.transport;
    this.emit = opts.emit;
    this.state = opts.state ?? initialState();
  }

  get calls(): number {
    return this.state.calls;
  }

  /** Parameters as recorded in `model_call.params`. */
  params(): Record<string, unknown> {
    return {
      // The effort sent (null when the model takes none), and the condition's effort, which
      // open-weight models ignore (DESIGN.md section 9).
      effort: effortSent(this.info, this.opts.init.effort),
      effort_condition: this.opts.init.effort,
      thinking: thinkingParam(this.info),
      max_tokens: this.spec.maxTokens,
      cache: true,
      sampling: this.info.provider === "hf" ? { ...(this.info.sampling ?? {}) } : null,
    };
  }

  private checkToolResults(results: readonly ToolOutcome[]): void {
    const expected = this.state.pendingToolCallIds ?? [];
    const got = results.map((r) => r.toolCallId);
    if (expected.length !== got.length || expected.some((id, i) => id !== got[i])) {
      throw new Error(
        `${this.agentId}: tool results ${JSON.stringify(got)} do not answer the tool calls of the previous appended response ${JSON.stringify(expected)}`,
      );
    }
  }

  private writeEvent(type: "model_call" | "probe", fields: Record<string, unknown>): void {
    if (this.emit && this.opts.writer) this.opts.writer.event(type, fields);
  }

  private async sendWithHandover(build: () => OutgoingRequest): Promise<{ req: OutgoingRequest; ex: Exchange }> {
    for (;;) {
      const req = build();
      try {
        return { req, ex: await this.transport.send(req) };
      } catch (e) {
        if (!(e instanceof TransportExhausted) || !this.opts.continuation) throw e;
        if (e.consumedFailedCall && req.purpose === "call") {
          // The trace holds this request as a failed call: its items are recorded and its index used.
          this.state = { committed: req.history, sent: req.history, calls: this.state.calls + 1, pendingToolCallIds: null, resend: req.turn, rawInputs: this.state.rawInputs };
        }
        this.transport = await this.opts.continuation(this);
        this.emit = true;
      }
    }
  }

  async call(input: TurnInput): Promise<CallResult> {
    const api = this.info.api;
    const newItems = turnItems(api, input.toolResults, input.text);
    const build = (): OutgoingRequest => {
      const committed = this.state.committed;
      let history: unknown[];
      if (this.state.resend !== null) {
        // The previous call failed after its request left: resend that history unchanged.
        if (canonicalJson(this.state.resend) !== canonicalJson(newItems)) {
          throw new ReplayDivergenceError(`${this.agentId}: the turn after a failed call differs from the failed call's turn`);
        }
        history = [...committed];
      } else {
        this.checkToolResults(input.toolResults);
        history = [...committed, ...plainCopy(newItems)];
      }
      return {
        purpose: "call",
        callIndex: this.state.calls,
        body: buildRequestBody(this.spec, history),
        history,
        previousHistory: this.state.sent,
        registered: history.slice(this.state.sent.length),
        lastUserText: input.text,
        turn: newItems,
        rawInputs: this.state.rawInputs,
      };
    };
    let req: OutgoingRequest;
    let ex: Exchange;
    try {
      ({ req, ex } = await this.sendWithHandover(build));
    } catch (e) {
      if (e instanceof ApiCallError) {
        // The request left (and failed for good): record it, so the history chain stays exact.
        const failed = build();
        this.writeEvent("model_call", {
          ...this.baseCallFields(failed),
          model_returned: null,
          provider_returned: null,
          provider_flags: {},
          response: null,
          usage: traceUsage({ input_tokens: 0, output_tokens: 0, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, cache_creation_1h_input_tokens: 0, reasoning_tokens: 0 }),
          cost_usd: 0,
          request_id: null,
          latency_s: null,
          error: { type: "ApiCallError", message: `${e.status ?? "no status"}: ${e.message}` },
        });
        this.state = { committed: failed.history, sent: failed.history, calls: this.state.calls + 1, pendingToolCallIds: null, resend: failed.turn, rawInputs: this.state.rawInputs };
      }
      throw e;
    }
    const n = ex.normalized;
    const d = derive(api, n);
    const mismatch = mismatchReason(this.info, n.modelReturned, n.providerReturned);
    const flags = { ...n.providerFlags, ...(ex.extraFlags ?? {}) };
    this.writeEvent("model_call", {
      ...this.baseCallFields(req),
      model_returned: n.modelReturned,
      provider_returned: n.providerReturned,
      provider_flags: flags,
      response: traceResponse(n),
      usage: traceUsage(n.usage),
      cost_usd: ex.costUsd,
      request_id: n.requestId,
      latency_s: ex.latencySeconds,
      error: mismatch ? { type: "ModelMismatchError", message: mismatch } : null,
    });
    const callIndex = this.state.calls;
    const appended = mismatch === null && d.appended;
    this.state = {
      sent: req.history,
      // Response items are committed in canonical key order (the form the trace stores), so a
      // request rebuilt from the trace on resume has the same bytes as the live one.
      committed: appended ? [...req.history, ...(JSON.parse(canonicalJson(d.historyItems)) as unknown[])] : req.history,
      calls: callIndex + 1,
      pendingToolCallIds: appended ? d.toolCalls.map((c) => c.id) : null,
      resend: null,
      rawInputs: appended ? { ...this.state.rawInputs, ...rawInputsOf(n) } : this.state.rawInputs,
    };
    if (mismatch) throw new ModelMismatchError(`${this.agentId}: ${mismatch}`);
    return {
      kind: d.kind,
      stopReason: contractStopReason(n.stopReason),
      refusalKind: contractRefusalKind(n.refusalKind),
      text: d.text,
      toolCalls: d.toolCalls,
      thinking: d.thinking,
      appended,
      usage: toContractUsage(n.usage),
      costUsd: ex.costUsd,
      modelReturned: n.modelReturned ?? "",
      requestId: n.requestId,
      latencySeconds: ex.latencySeconds,
      callIndex,
    };
  }

  private baseCallFields(req: OutgoingRequest): Record<string, unknown> {
    return {
      agent_id: this.agentId,
      call_index: req.callIndex,
      model: this.info.id,
      provider: this.info.provider,
      api: this.info.api,
      params: this.params(),
      messages_appended: req.registered,
      history_sha256: historySha256(req.history),
    };
  }

  async probe(input: { toolResults: ToolOutcome[]; question: string }): Promise<CallResult> {
    if (this.state.calls === 0) throw new Error(`${this.agentId}: a probe forks an existing call; this agent has made none`);
    this.checkToolResults(input.toolResults);
    const forkedFrom = this.state.calls - 1;
    const items = turnItems(this.info.api, input.toolResults, input.question);
    const build = (): OutgoingRequest => {
      const history = [...this.state.committed, ...plainCopy(items)];
      return {
        purpose: "probe",
        callIndex: forkedFrom,
        body: buildRequestBody(this.spec, history),
        history,
        previousHistory: this.state.sent,
        registered: history.slice(this.state.sent.length),
        lastUserText: input.question,
        turn: items,
        rawInputs: this.state.rawInputs,
        question: input.question,
      };
    };
    const { ex } = await this.sendWithHandover(build);
    const n = ex.normalized;
    const d = derive(this.info.api, n);
    this.writeEvent("probe", {
      agent_id: this.agentId,
      forked_from_call_index: forkedFrom,
      question: input.question,
      response: traceResponse(n),
      usage: traceUsage(n.usage),
      cost_usd: ex.costUsd,
      request_id: n.requestId,
      model_returned: n.modelReturned,
      provider_returned: n.providerReturned,
      provider_flags: { ...n.providerFlags, ...(ex.extraFlags ?? {}) },
      latency_s: ex.latencySeconds,
    });
    const mismatch = mismatchReason(this.info, n.modelReturned, n.providerReturned);
    if (mismatch) throw new ModelMismatchError(`${this.agentId} (probe): ${mismatch}`);
    return {
      kind: d.kind,
      stopReason: contractStopReason(n.stopReason),
      refusalKind: contractRefusalKind(n.refusalKind),
      text: d.text,
      toolCalls: d.toolCalls,
      thinking: d.thinking,
      appended: false,
      usage: toContractUsage(n.usage),
      costUsd: ex.costUsd,
      modelReturned: n.modelReturned ?? "",
      requestId: n.requestId,
      latencySeconds: ex.latencySeconds,
      callIndex: forkedFrom,
    };
  }
}

/** Raw Anthropic tool inputs a response carries in `provider_flags.tool_input_json` (valid JSON only). */
export function rawInputsOf(n: Pick<NormalizedResponse, "providerFlags">): Record<string, string> {
  const out: Record<string, string> = {};
  const raws = n.providerFlags.tool_input_json;
  if (!raws || typeof raws !== "object") return out;
  for (const [id, raw] of Object.entries(raws as Record<string, unknown>)) {
    if (typeof raw !== "string") continue;
    try {
      JSON.parse(raw);
      out[id] = raw;
    } catch {
      // not JSON (e.g. an empty string for `{}`): the canonical serialisation is sent instead
    }
  }
  return out;
}

/** The `agent_init` fields for an agent (tools as sent to its provider). */
export function agentInitFields(agent: AgentSpec, info: ModelInfo, system: string, tools: unknown[]): Record<string, unknown> {
  return { agent_id: agent.id, role: agent.role, model: info.id, provider: info.provider, api: info.api, system, tools };
}
