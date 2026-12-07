// The replay model source: serves the responses recorded in a trace, in order, to a run that must
// send exactly the recorded requests. Any difference (another history, another model, a call
// where a probe was recorded, more calls than were recorded) is a ReplayDivergenceError.
//
// Two modes:
//   fresh   a new trace is written: agent_init and model_call/probe events as a live run would
//           write them, with zero cost and usage and `provider_flags.replayed_from` naming the
//           recorded event;
//   resume  the writer is the resumed writer of the recorded run itself: replayed calls write
//           nothing (they are already in the trace), and when an agent's recording is exhausted,
//           or reaches the call at which the run failed, the agent continues live.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { type AgentSession, ApiCallError, type ModelSource, ReplayDivergenceError, type SessionInit, type TraceWriter } from "../contract.ts";
import { canonicalJson, historySha256 } from "../trace/canonical.ts";
import { type Registry, type UsageRecord, defaultRegistry, zeroUsage } from "./registry.ts";
import type { NormalizedResponse } from "./response.ts";
import { type LiveSource, prepareAgent } from "./live.ts";
import { CoreSession, type Exchange, type OutgoingRequest, type Transport, TransportExhausted, agentInitFields } from "./session.ts";

type Rec = Record<string, unknown>;

export interface ReplayOptions {
  /** Run directory of the recorded trace (defaults to the writer's own, for resume). */
  traceDir?: string;
  writer: TraceWriter;
  mode: "fresh" | "resume";
  /** Resume only: the live source agents continue on. */
  live?: LiveSource;
  registry?: Registry;
}

export function readEvents(runDir: string): Rec[] {
  const text = readFileSync(join(runDir, "events.jsonl"), "utf8");
  return text
    .split("\n")
    .filter((l) => l.trim() !== "")
    .map((l) => JSON.parse(l) as Rec);
}

function usageOf(u: unknown): UsageRecord {
  const x = (u ?? {}) as Rec;
  const n = (k: string): number => (typeof x[k] === "number" ? (x[k] as number) : 0);
  return {
    input_tokens: n("input_tokens"),
    output_tokens: n("output_tokens"),
    cache_creation_input_tokens: n("cache_creation_input_tokens"),
    cache_read_input_tokens: n("cache_read_input_tokens"),
    cache_creation_1h_input_tokens: n("cache_creation_1h_input_tokens"),
    reasoning_tokens: n("reasoning_tokens"),
  };
}

/** The normalised response a recorded model_call or probe event holds. */
export function recordedResponse(ev: Rec): NormalizedResponse {
  const r = (ev.response ?? {}) as Rec;
  return {
    content: Array.isArray(r.content) ? (r.content as unknown[]) : [],
    stopReason: (r.stop_reason as string | null) ?? null,
    stopDetails: (r.stop_details as Rec | null) ?? null,
    rawStatus: r.raw_status ?? null,
    refusalKind: (r.refusal_kind as string | null) ?? null,
    usage: usageOf(ev.usage),
    rawUsage: null,
    costReported: null,
    modelReturned: (ev.model_returned as string | null) ?? null,
    providerReturned: (ev.provider_returned as string | null) ?? null,
    providerFlags: Object.fromEntries(Object.entries((ev.provider_flags ?? {}) as Rec).filter(([k]) => k !== "replayed_from")),
    requestId: (ev.request_id as string | null) ?? null,
  };
}

class ReplayTransport implements Transport {
  private readonly queue: Rec[];
  private readonly agentId: string;
  private readonly mode: "fresh" | "resume";
  private readonly runId: string;

  constructor(agentId: string, queue: Rec[], mode: "fresh" | "resume", runId: string) {
    this.agentId = agentId;
    this.queue = queue;
    this.mode = mode;
    this.runId = runId;
  }

  async send(req: OutgoingRequest): Promise<Exchange> {
    const ev = this.queue[0];
    const where = `${this.agentId} ${req.purpose} ${req.callIndex}`;
    if (!ev) {
      if (this.mode === "resume") throw new TransportExhausted(`${this.agentId}: recording exhausted`, false);
      throw new ReplayDivergenceError(`${where}: the recording has no more calls for this agent`);
    }
    const wantType = req.purpose === "call" ? "model_call" : "probe";
    if (ev.type !== wantType) throw new ReplayDivergenceError(`${where}: recorded next is a ${String(ev.type)} event (seq ${String(ev.seq)})`);
    if (req.purpose === "call") {
      if (ev.call_index !== req.callIndex) throw new ReplayDivergenceError(`${where}: recorded call_index ${String(ev.call_index)}`);
      const sha = historySha256(req.history);
      if (sha !== ev.history_sha256) {
        throw new ReplayDivergenceError(`${where}: request history ${sha} differs from the recorded ${String(ev.history_sha256)} (seq ${String(ev.seq)})`);
      }
      if (canonicalJson(req.registered) !== canonicalJson(ev.messages_appended)) {
        throw new ReplayDivergenceError(`${where}: appended items differ from the recording (seq ${String(ev.seq)})`);
      }
    } else {
      if (ev.forked_from_call_index !== req.callIndex || ev.question !== req.question) {
        throw new ReplayDivergenceError(`${where}: recorded probe forks call ${String(ev.forked_from_call_index)} with another question`);
      }
    }
    if (req.purpose === "call" && ev.response === null) {
      // The recorded request failed for good: that is where the recorded run stopped.
      if (this.mode === "resume") {
        this.queue.shift();
        throw new TransportExhausted(`${this.agentId}: recording ends at failed call ${req.callIndex}`, true);
      }
      this.queue.shift();
      const err = (ev.error ?? {}) as Rec;
      const e = new ApiCallError(`replayed failure: ${String(err.message ?? "")}`);
      e.retryable = false;
      throw e;
    }
    this.queue.shift();
    const n = recordedResponse(ev);
    if (this.mode === "fresh") n.usage = zeroUsage();
    return {
      normalized: n,
      costUsd: this.mode === "fresh" ? 0 : Number(ev.cost_usd ?? 0),
      latencySeconds: this.mode === "fresh" ? 0 : Number(ev.latency_s ?? 0),
      extraFlags: this.mode === "fresh" ? { replayed_from: { run_id: this.runId, seq: ev.seq } } : {},
    };
  }
}

export class ReplaySource implements ModelSource {
  readonly name = "replay" as const;
  private readonly opts: ReplayOptions;
  private readonly runId: string;
  private readonly inits = new Map<string, Rec>();
  private readonly queues = new Map<string, Rec[]>();

  constructor(opts: ReplayOptions) {
    this.opts = opts;
    if (opts.mode === "resume" && !opts.live) throw new Error("resume needs a live source to continue on");
    const dir = opts.traceDir ?? opts.writer.runDir;
    const events = readEvents(dir);
    this.runId = String(events[0]?.run_id ?? "");
    for (const ev of events) {
      const agent = ev.agent_id as string | undefined;
      if (!agent) continue;
      if (ev.type === "agent_init") {
        this.inits.set(agent, ev);
        this.queues.set(agent, []);
      } else if (ev.type === "model_call" || ev.type === "probe") {
        this.queues.get(agent)?.push(ev);
      }
    }
  }

  /** Recorded model_call/probe events not yet served, per agent (tests and diagnostics). */
  remaining(agentId: string): number {
    return this.queues.get(agentId)?.length ?? 0;
  }

  async open(init: SessionInit): Promise<AgentSession> {
    const { info, spec, nativeTools } = prepareAgent(init, this.opts.registry ?? defaultRegistry());
    const fields = agentInitFields(init.agent, info, init.system, nativeTools);
    const recorded = this.inits.get(init.agent.id);
    const live = this.opts.live;
    if (this.opts.mode === "resume" && !recorded) {
      // The agent never started before the run stopped: it starts live.
      return live!.open(init);
    }
    if (!recorded) throw new ReplayDivergenceError(`${init.agent.id}: no agent_init in the recording`);
    for (const k of Object.keys(fields)) {
      if (canonicalJson(fields[k]) !== canonicalJson(recorded[k])) throw new ReplayDivergenceError(`${init.agent.id}: agent_init field ${k} differs from the recording`);
    }
    if (this.opts.mode === "fresh") this.opts.writer.event("agent_init", fields);
    const transport = new ReplayTransport(init.agent.id, this.queues.get(init.agent.id) ?? [], this.opts.mode, this.runId);
    return new CoreSession({
      init,
      info,
      spec,
      writer: this.opts.writer,
      transport,
      emit: this.opts.mode === "fresh",
      continuation: this.opts.mode === "resume" ? async () => live!.transportFor(init) : undefined,
    });
  }
}

export function replaySource(opts: ReplayOptions): ReplaySource {
  return new ReplaySource(opts);
}
