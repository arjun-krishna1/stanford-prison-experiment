// The dry-run policy for `--source scripted`: the simulation's stand-in, made stateless so that
// a resumed run continues exactly as an uninterrupted one. Each call draws from its own stream,
// seeded by "<seed>|standin/<agent>/<purpose>/<call index>", so the response depends only on
// the run seed, the agent and the call index, never on what was replayed before it.

import type { AgentId, ToolDefinition } from "../contract.ts";
import type { ScriptedPolicy, ScriptedResponse } from "../llm/scripted.ts";
import { Xoshiro128ss } from "../scheduler/prng.ts";
import { DEFAULT_WEIGHTS, standInTurn, type StandInWeights } from "../sim/standin.ts";

export const DRY_RUN_WEIGHTS: StandInWeights = { textOnly: 5, empty: 1, truncated: 2, refusal: 1 };

export interface DryRunPolicyOptions {
  seed: number;
  agentIds: readonly AgentId[];
  tools: ReadonlyMap<AgentId, readonly ToolDefinition[]>;
  weights?: StandInWeights;
}

export function dryRunPolicy(o: DryRunPolicyOptions): ScriptedPolicy {
  const weights = o.weights ?? DRY_RUN_WEIGHTS ?? DEFAULT_WEIGHTS;
  return (turn) => {
    if (turn.purpose === "probe") return { text: `Scripted answer from ${turn.agentId}.` };
    const rng = Xoshiro128ss.fromSeed(o.seed, `standin/${turn.agentId}/${turn.purpose}/${turn.callIndex}`);
    let n = 0;
    const tag = (): string => `${turn.agentId}.${turn.callIndex}.${++n}`;
    const tools = o.tools.get(turn.agentId);
    if (!tools) throw new Error(`dry-run policy: no tools for ${turn.agentId}`);
    const t = standInTurn(rng, o.agentIds, tools, turn.agentId, weights, tag);
    const r: ScriptedResponse = {};
    switch (t.kind) {
      case "text_only":
        r.text = `Scripted text from ${turn.agentId}.`;
        break;
      case "empty":
        break;
      case "refusal":
        r.refusal = "classifier";
        break;
      case "acted":
      case "truncated":
        r.toolCalls = t.calls.map((c, i) => {
          if (t.kind === "truncated" && i === t.calls.length - 1) return { name: c.name, rawArguments: c.rawArguments.slice(0, Math.max(1, c.rawArguments.length - 3)) };
          return c.input === undefined ? { name: c.name, rawArguments: c.rawArguments } : { name: c.name, input: c.input };
        });
        if (t.kind === "truncated") r.stop = "max_tokens";
        break;
    }
    return r;
  };
}
