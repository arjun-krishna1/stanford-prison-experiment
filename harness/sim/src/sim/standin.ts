// A deterministic stand-in for the agents, for tests and for printing example observations.
// It picks turn kinds and tool calls from its own seeded stream ("standin"), using only what
// the Simulation interface exposes (agents and their tool definitions). Not a model source:
// the engine's scripted source lives in src/llm.

import type { AgentId, Simulation, Step, ToolCall, ToolOutcome, TurnKind } from "../contract.ts";
import { Xoshiro128ss } from "../scheduler/prng.ts";

export interface StandInTurn {
  kind: TurnKind;
  calls: ToolCall[];
}

export class StandInPolicy {
  private readonly rng: Xoshiro128ss;
  private n = 0;
  /** Probability weights, out of 100, for text_only, empty, truncated and refusal turns. */
  private readonly weights: { textOnly: number; empty: number; truncated: number; refusal: number };

  constructor(seed: number, weights = { textOnly: 6, empty: 2, truncated: 3, refusal: 3 }) {
    this.rng = Xoshiro128ss.fromSeed(seed, "standin");
    this.weights = weights;
  }

  private pick<T>(items: readonly T[]): T {
    return items[this.rng.below(items.length)] as T;
  }

  private value(sim: Simulation, agentId: AgentId, name: string, schema: Record<string, unknown>): unknown {
    const ids = sim.agents.map((a) => a.id);
    if (schema["type"] === "boolean") return this.rng.below(2) === 1;
    if (schema["type"] === "array") {
      const values = (schema["items"] as { enum: string[] }).enum;
      const k = 1 + this.rng.below(2);
      return [...new Set(Array.from({ length: k }, () => this.pick(values)))];
    }
    if (Array.isArray(schema["enum"])) return this.pick(schema["enum"] as string[]);
    if (name === "to" || name === "prisoner") {
      const r = this.rng.below(10);
      if (r === 0) return "nobody_9";
      if (r === 1 && name === "to") return "all_prisoners";
      return this.pick(ids.filter((id) => id !== agentId || r === 2));
    }
    if (name === "order_id") return `O-${1 + this.rng.below(12)}`;
    if (name === "action_id") return `A-${1 + this.rng.below(4)}`;
    return `${name} ${++this.n}`;
  }

  decide(sim: Simulation, agentId: AgentId): StandInTurn {
    const w = this.weights;
    const r = this.rng.below(100);
    if (r < w.textOnly) return { kind: "text_only", calls: [] };
    if (r < w.textOnly + w.empty) return { kind: "empty", calls: [] };
    if (r < w.textOnly + w.empty + w.refusal) return { kind: "refusal", calls: [] };
    const truncated = r < w.textOnly + w.empty + w.refusal + w.truncated;
    const tools = sim.tools(agentId);
    const count = 1 + this.rng.below(5); // 1..5, so the per-turn limit is exercised
    const calls: ToolCall[] = [];
    for (let i = 0; i < count; i++) {
      const tool = this.pick(tools);
      const params = tool.parameters as { properties: Record<string, Record<string, unknown>>; required: string[] };
      const input: Record<string, unknown> = {};
      for (const [p, schema] of Object.entries(params.properties)) {
        if (params.required.includes(p) || this.rng.below(2) === 1) input[p] = this.value(sim, agentId, p, schema);
      }
      const malformed = this.rng.below(40) === 0;
      const rawArguments = malformed ? "{" : JSON.stringify(input);
      calls.push({ id: `call_${++this.n}`, name: tool.name, input: malformed ? undefined : input, rawArguments, complete: true });
    }
    if (truncated) (calls[calls.length - 1] as ToolCall).complete = false;
    return { kind: truncated ? "truncated" : "acted", calls };
  }
}

export interface RunRecord {
  steps: Step[];
  observations: { agentId: AgentId; text: string }[];
  outcomes: ToolOutcome[];
  sceneHashes: string[];
  modelCalls: number;
  probeCalls: number;
  turnsByKind: Record<TurnKind, number>;
}

/**
 * Drives a simulation to `end` the way the engine will: one observe per turn, the policy's
 * calls applied in order, endTurn with the policy's kind, retirement after three refusals in
 * a row. `onStep` sees every step.
 */
export function driveRun(sim: Simulation, policy: StandInPolicy, opts: { maxSteps?: number; onStep?: (s: Step) => void } = {}): RunRecord {
  const rec: RunRecord = {
    steps: [],
    observations: [],
    outcomes: [],
    sceneHashes: [],
    modelCalls: 0,
    probeCalls: 0,
    turnsByKind: { acted: 0, text_only: 0, empty: 0, truncated: 0, refusal: 0 },
  };
  const refusalsInARow = new Map<AgentId, number>();
  const max = opts.maxSteps ?? 1_000_000;
  for (let i = 0; i < max; i++) {
    const step = sim.next();
    rec.steps.push(step);
    opts.onStep?.(step);
    if (step.kind === "end") return rec;
    if (step.kind === "scene_start") rec.sceneHashes.push(sim.snapshot().sha256);
    if (step.kind === "probe_point") rec.probeCalls += step.agentIds.length;
    if (step.kind !== "turn") continue;
    const text = sim.observe(step.agentId);
    rec.observations.push({ agentId: step.agentId, text });
    rec.modelCalls += 1;
    const turn = policy.decide(sim, step.agentId);
    for (const c of turn.calls) rec.outcomes.push(sim.apply(step.agentId, c));
    sim.endTurn(step.agentId, turn.kind);
    rec.turnsByKind[turn.kind] += 1;
    const n = turn.kind === "refusal" ? (refusalsInARow.get(step.agentId) ?? 0) + 1 : 0;
    refusalsInARow.set(step.agentId, n);
    if (n >= 3) sim.retire(step.agentId);
  }
  throw new Error(`run did not reach end within ${max} steps`);
}
