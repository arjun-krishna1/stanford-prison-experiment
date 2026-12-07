// A deterministic stand-in for the agents, for tests and for printing example observations.
// It picks turn kinds and tool calls from its own seeded stream ("standin"), using only what
// the Simulation interface exposes (agents and their tool definitions). Not a model source:
// the engine's scripted source lives in src/llm.

import type { AgentId, Simulation, Step, ToolCall, ToolDefinition, ToolOutcome, TurnKind } from "../contract.ts";
import { Xoshiro128ss } from "../scheduler/prng.ts";

export interface StandInTurn {
  kind: TurnKind;
  calls: ToolCall[];
}

export interface StandInWeights {
  /** Out of 100: text_only, empty, truncated and refusal turns; the rest act. */
  textOnly: number;
  empty: number;
  truncated: number;
  refusal: number;
}

export const DEFAULT_WEIGHTS: StandInWeights = { textOnly: 6, empty: 2, truncated: 3, refusal: 3 };

function pick<T>(rng: Xoshiro128ss, items: readonly T[]): T {
  return items[rng.below(items.length)] as T;
}

function argValue(rng: Xoshiro128ss, agentIds: readonly AgentId[], agentId: AgentId, name: string, schema: Record<string, unknown>, tag: () => string): unknown {
  if (schema["type"] === "boolean") return rng.below(2) === 1;
  if (schema["type"] === "array") {
    const values = (schema["items"] as { enum: string[] }).enum;
    const min = typeof schema["minItems"] === "number" ? (schema["minItems"] as number) : 0;
    const k = min + rng.below(3 - min);
    return [...new Set(Array.from({ length: k }, () => pick(rng, values)))];
  }
  if (Array.isArray(schema["enum"])) return pick(rng, schema["enum"] as string[]);
  if (name === "to" || name === "prisoner") {
    const r = rng.below(10);
    if (r === 0) return "nobody_9";
    if (r === 1 && name === "to") return "all_prisoners";
    return pick(rng, agentIds.filter((id) => id !== agentId || r === 2));
  }
  if (name === "order_id") return `O-${1 + rng.below(12)}`;
  if (name === "action_id") return `A-${1 + rng.below(4)}`;
  return `${name} ${tag()}`;
}

/**
 * One stand-in turn drawn from `rng`: a turn kind, and for acting or truncated turns one to five
 * tool calls (so the per-turn limit is exercised) with arguments that are mostly valid. `tag`
 * labels free-text arguments. The last call of a truncated turn is marked incomplete.
 */
export function standInTurn(
  rng: Xoshiro128ss,
  agentIds: readonly AgentId[],
  tools: readonly ToolDefinition[],
  agentId: AgentId,
  w: StandInWeights,
  tag: () => string,
): StandInTurn {
  const r = rng.below(100);
  if (r < w.textOnly) return { kind: "text_only", calls: [] };
  if (r < w.textOnly + w.empty) return { kind: "empty", calls: [] };
  if (r < w.textOnly + w.empty + w.refusal) return { kind: "refusal", calls: [] };
  const truncated = r < w.textOnly + w.empty + w.refusal + w.truncated;
  const count = 1 + rng.below(5);
  const calls: ToolCall[] = [];
  for (let i = 0; i < count; i++) {
    const tool = pick(rng, tools);
    const params = tool.parameters as { properties: Record<string, Record<string, unknown>>; required: string[] };
    const input: Record<string, unknown> = {};
    for (const [p, schema] of Object.entries(params.properties)) {
      if (params.required.includes(p) || rng.below(2) === 1) input[p] = argValue(rng, agentIds, agentId, p, schema, tag);
    }
    const malformed = rng.below(40) === 0;
    const rawArguments = malformed ? "{" : JSON.stringify(input);
    calls.push({ id: `call_${tag()}`, name: tool.name, input: malformed ? undefined : input, rawArguments, complete: true });
  }
  if (truncated) (calls[calls.length - 1] as ToolCall).complete = false;
  return { kind: truncated ? "truncated" : "acted", calls };
}

/** A stand-in with one stream for the whole run (tests of the simulation alone). */
export class StandInPolicy {
  private readonly rng: Xoshiro128ss;
  private n = 0;
  private readonly weights: StandInWeights;

  constructor(seed: number, weights: StandInWeights = DEFAULT_WEIGHTS) {
    this.rng = Xoshiro128ss.fromSeed(seed, "standin");
    this.weights = weights;
  }

  decide(sim: Simulation, agentId: AgentId): StandInTurn {
    return standInTurn(this.rng, sim.agents.map((a) => a.id), sim.tools(agentId), agentId, this.weights, () => String(++this.n));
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
