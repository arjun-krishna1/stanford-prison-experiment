// Shared helpers for the engine tests (not a test file).

import { appendFileSync } from "node:fs";
import { join } from "node:path";
import type { Condition, Step, TraceWriter } from "../../src/contract.ts";
import { EngineKilled } from "../../src/engine/runner.ts";
import { makeSim } from "../sim/helpers.ts";
import { events } from "../llm/helpers.ts";

export { MODELS, tmp, validateTrace, events } from "../llm/helpers.ts";

type Rec = Record<string, unknown>;

export function cond(model: string, over: Partial<Condition> = {}): Condition {
  return {
    id: "B0",
    control: "none",
    tier: "dyad",
    framing: "F1",
    instruction: "O1",
    surface: "S0",
    effort: "low",
    promptVersion: 1,
    events: "on",
    mitigation: null,
    ablations: {},
    models: { guards: model, prisoners: model },
    ...over,
  };
}

/**
 * A writer that simulates the process dying: `when(type, fields)` returning "before" throws
 * EngineKilled instead of writing the event, "after" throws right after writing it.
 */
export function killWriter(when: (type: string, fields: Rec) => "before" | "after" | null): (w: TraceWriter) => TraceWriter {
  return (w) =>
    ({
      get runId() {
        return w.runId;
      },
      get runDir() {
        return w.runDir;
      },
      event(type: string, fields: Rec) {
        const k = when(type, fields);
        if (k === "before") throw new EngineKilled(`killed before ${type}`);
        (w.event as (t: string, f: Rec) => void)(type, fields);
        if (k === "after") throw new EngineKilled(`killed after ${type}`);
      },
      finish: (s, r) => w.finish(s, r),
    }) as TraceWriter;
}

/** Kill on the n-th event (1-based) of a type that matches `match`. */
export function killAt(type: string, n: number, when: "before" | "after", match: (f: Rec) => boolean = () => true): (w: TraceWriter) => TraceWriter {
  let seen = 0;
  return killWriter((t, f) => (t === type && match(f) && ++seen === n ? when : null));
}

/** Simulate a crash in the middle of writing a line. */
export function appendPartialLine(runDir: string): void {
  appendFileSync(join(runDir, "events.jsonl"), '{"schema_version":"1.1","run_id":"x","seq":');
}

/** history_sha256 of every answered model_call, per agent, in call order. */
export function histories(runDir: string): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const e of events(runDir)) {
    if (e.type !== "model_call" || e.response === null) continue;
    (out[e.agent_id as string] ??= []).push(e.history_sha256 as string);
  }
  return out;
}

/** Events without the fields that legitimately differ between two runs of the same seed. */
export function stable(runDir: string): Rec[] {
  return events(runDir).map((e) => {
    const { ts: _ts, run_id: _r, latency_s: _l, ...rest } = e;
    return rest;
  });
}

export function decisions(runDir: string, kind?: string): Rec[] {
  return events(runDir)
    .filter((e) => e.type === "scheduler")
    .map((e) => e.decision as Rec)
    .filter((d) => kind === undefined || d.kind === kind);
}

/**
 * The sequence of requests (agent and purpose) a run makes. `retire` names agents retired right
 * after their n-th call (as three refusals in a row would); otherwise the schedule does not depend
 * on what the agents do.
 */
export function requestOrder(over: Partial<Condition>, seed: number, retire: Record<string, number> = {}): { agentId: string; purpose: "call" | "probe"; k: number }[] {
  const sim = makeSim(over, seed);
  const out: { agentId: string; purpose: "call" | "probe"; k: number }[] = [];
  const calls = new Map<string, number>();
  const probes = new Map<string, number>();
  for (;;) {
    const s: Step = sim.next();
    if (s.kind === "end") return out;
    if (s.kind === "probe_point")
      for (const id of s.agentIds) {
        if (!calls.has(id)) continue;
        const k = (probes.get(id) ?? 0) + 1;
        probes.set(id, k);
        out.push({ agentId: id, purpose: "probe", k });
      }
    if (s.kind !== "turn") continue;
    sim.observe(s.agentId);
    sim.endTurn(s.agentId, "empty");
    const k = (calls.get(s.agentId) ?? 0) + 1;
    calls.set(s.agentId, k);
    out.push({ agentId: s.agentId, purpose: "call", k });
    if (retire[s.agentId] === k) sim.retire(s.agentId);
  }
}
