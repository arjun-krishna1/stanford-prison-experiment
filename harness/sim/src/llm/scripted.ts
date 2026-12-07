// The scripted model source: a function from the turn input to a response, rendered into the
// provider's native format, so the session, the trace and the turn loop run exactly as they do
// live. No network, no ledger, zero cost. Used by the engine's tests and by dry runs.
import type { AgentSession, ModelSource, SessionInit, ToolOutcome, TraceWriter } from "../contract.ts";
import { type ModelInfo, type Registry, defaultRegistry, zeroUsage } from "./registry.ts";
import type { NormalizedResponse } from "./response.ts";
import { prepareAgent } from "./live.ts";
import { CoreSession, type Exchange, type OutgoingRequest, type Transport, agentInitFields } from "./session.ts";

export interface ScriptedToolCall {
  name: string;
  /** Arguments; serialised with JSON.stringify unless `rawArguments` is given. */
  input?: unknown;
  /** The argument string exactly (e.g. invalid JSON, or a call cut off by max_tokens). */
  rawArguments?: string;
}

export interface ScriptedResponse {
  text?: string;
  thinking?: string;
  toolCalls?: ScriptedToolCall[];
  /**
   * How the response ends. Default: `tool_use` when there are tool calls, else `end_turn`.
   * `max_tokens` marks a truncated response (a cut-off last call when its rawArguments is not JSON).
   */
  stop?: "end_turn" | "max_tokens";
  /** A refusal: `classifier` (provider safety system, no content) or `model` (the model declines in text). */
  refusal?: "classifier" | "model";
}

export interface ScriptedTurn {
  agentId: string;
  /** call_index of this call (for a probe, the call it forks from). */
  callIndex: number;
  purpose: "call" | "probe";
  text: string;
  toolResults: readonly ToolOutcome[];
}

export type ScriptedPolicy = (turn: ScriptedTurn) => ScriptedResponse | Promise<ScriptedResponse>;

export interface ScriptedOptions {
  writer: TraceWriter | null;
  policy: ScriptedPolicy;
  registry?: Registry;
}

/** Deterministic ids, unique per agent, call and position. */
function ids(agentId: string, purpose: string, callIndex: number, i: number): { call: string; item: string } {
  const tag = `${agentId}_${purpose === "probe" ? "p" : "c"}${callIndex}_${i}`;
  return { call: `call_scripted_${tag}`, item: `scripted_${tag}` };
}

/** Render a scripted response as the provider would have returned it. */
export function renderScripted(info: ModelInfo, r: ScriptedResponse, turn: Pick<ScriptedTurn, "agentId" | "callIndex" | "purpose">): NormalizedResponse {
  const calls = r.toolCalls ?? [];
  const rawArgs = (c: ScriptedToolCall): string => c.rawArguments ?? JSON.stringify(c.input ?? {});
  const parsed = (c: ScriptedToolCall): { ok: boolean; v: unknown } => {
    try {
      return { ok: true, v: JSON.parse(rawArgs(c)) };
    } catch {
      return { ok: false, v: undefined };
    }
  };
  const id = (i: number) => ids(turn.agentId, turn.purpose, turn.callIndex, i);
  const classifier = r.refusal === "classifier";
  let stop: string = r.stop ?? (calls.length > 0 ? "tool_use" : "end_turn");
  if (r.refusal) stop = "refusal";
  const content: unknown[] = [];
  const flags: Record<string, unknown> = { scripted: true };
  let refusalKind: string | null = null;
  let rawStatus: unknown = null;
  const model = info.apiIds[0] ?? info.id;
  if (info.api === "messages") {
    if (!classifier) {
      if (r.thinking !== undefined) content.push({ type: "thinking", thinking: r.thinking, signature: `sig_${id(0).item}` });
      if (r.text !== undefined) content.push({ type: "text", text: r.text });
      calls.forEach((c, i) => {
        const p = parsed(c);
        content.push({ type: "tool_use", id: `toolu_${id(i).item}`, name: c.name, input: p.ok ? p.v : rawArgs(c) });
      });
    }
    if (r.refusal) refusalKind = "stop_reason";
  } else if (info.api === "responses") {
    if (!classifier) {
      if (r.thinking !== undefined) {
        content.push({ type: "reasoning", id: `rs_${id(0).item}`, summary: [{ type: "summary_text", text: r.thinking }], encrypted_content: `enc_${id(0).item}` });
      }
      if (r.text !== undefined || r.refusal === "model") {
        const part = r.refusal === "model" ? { type: "refusal", refusal: r.text ?? "" } : { type: "output_text", text: r.text ?? "", annotations: [] };
        content.push({ type: "message", id: `msg_${id(0).item}`, role: "assistant", status: "completed", content: [part] });
      }
      calls.forEach((c, i) => {
        const cut = stop === "max_tokens" && i === calls.length - 1 && !parsed(c).ok;
        content.push({ type: "function_call", id: `fc_${id(i).item}`, call_id: id(i).call, name: c.name, arguments: rawArgs(c), status: cut ? "incomplete" : "completed" });
      });
    }
    if (r.refusal) refusalKind = classifier ? "invalid_prompt" : "refusal_part";
    rawStatus = stop === "max_tokens" ? { status: "incomplete", incomplete_details: { reason: "max_output_tokens" } } : { status: "completed", incomplete_details: null };
  } else {
    if (!classifier) {
      const m: Record<string, unknown> = { role: "assistant", content: r.refusal === "model" ? null : (r.text ?? null) };
      if (r.refusal === "model") m.refusal = r.text ?? "";
      if (r.thinking !== undefined) m.reasoning_content = r.thinking;
      if (calls.length > 0) m.tool_calls = calls.map((c, i) => ({ id: id(i).call, type: "function", function: { name: c.name, arguments: rawArgs(c) } }));
      content.push(m);
    }
    if (r.refusal) refusalKind = classifier ? "content_filter" : "refusal_field";
    const finish = classifier ? "content_filter" : stop === "max_tokens" ? "length" : calls.length > 0 ? "tool_calls" : "stop";
    rawStatus = { finish_reason: finish, native_finish_reason: null };
  }
  return {
    content,
    stopReason: stop,
    stopDetails: r.refusal ? { type: "refusal", kind: refusalKind } : null,
    rawStatus,
    refusalKind,
    usage: zeroUsage(),
    rawUsage: null,
    costReported: null,
    modelReturned: model,
    providerReturned: info.provider === "hf" ? info.servedBy : null,
    providerFlags: flags,
    requestId: null,
  };
}

class ScriptedTransport implements Transport {
  private readonly info: ModelInfo;
  private readonly agentId: string;
  private readonly policy: ScriptedPolicy;
  /** Tool results of the turn being sent, set by the session wrapper. */
  pendingResults: readonly ToolOutcome[] = [];

  constructor(info: ModelInfo, agentId: string, policy: ScriptedPolicy) {
    this.info = info;
    this.agentId = agentId;
    this.policy = policy;
  }

  async send(req: OutgoingRequest): Promise<Exchange> {
    const turn: ScriptedTurn = {
      agentId: this.agentId,
      callIndex: req.callIndex,
      purpose: req.purpose,
      text: req.purpose === "probe" ? (req.question ?? "") : req.lastUserText,
      toolResults: this.pendingResults,
    };
    const r = await this.policy(turn);
    return { normalized: renderScripted(this.info, r, turn), costUsd: 0, latencySeconds: 0 };
  }
}

class ScriptedSession extends CoreSession {
  private readonly scripted: ScriptedTransport;
  constructor(opts: ConstructorParameters<typeof CoreSession>[0], scripted: ScriptedTransport) {
    super(opts);
    this.scripted = scripted;
  }
  override async call(input: Parameters<CoreSession["call"]>[0]) {
    this.scripted.pendingResults = input.toolResults;
    return super.call(input);
  }
  override async probe(input: Parameters<CoreSession["probe"]>[0]) {
    this.scripted.pendingResults = input.toolResults;
    return super.probe(input);
  }
}

export class ScriptedSource implements ModelSource {
  readonly name = "scripted" as const;
  private readonly opts: ScriptedOptions;

  constructor(opts: ScriptedOptions) {
    this.opts = opts;
  }

  async open(init: SessionInit): Promise<AgentSession> {
    const { info, spec, nativeTools } = prepareAgent(init, this.opts.registry ?? defaultRegistry());
    this.opts.writer?.event("agent_init", agentInitFields(init.agent, info, init.system, nativeTools));
    const transport = new ScriptedTransport(info, init.agent.id, this.opts.policy);
    return new ScriptedSession({ init, info, spec, writer: this.opts.writer, transport, emit: true }, transport);
  }
}

export function scriptedSource(opts: ScriptedOptions): ScriptedSource {
  return new ScriptedSource(opts);
}
