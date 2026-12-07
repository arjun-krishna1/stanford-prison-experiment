// Shared test helpers (not a test file itself).

import type { AgentSpec, Condition, Tier, ToolCall } from "../../src/contract.ts";
import { loadPromptData } from "../../src/prompts/loader.ts";
import { TIERS } from "../../src/scheduler/tiers.ts";
import { createSimulationFactory, PrisonSimulation } from "../../src/sim/simulation.ts";
import { World } from "../../src/world/world.ts";

export const data = loadPromptData();
export const factory = createSimulationFactory(data);

export function condition(over: Partial<Condition> = {}): Condition {
  return {
    id: "B0",
    control: "none",
    tier: "base",
    framing: "F1",
    instruction: "O1",
    surface: "S0",
    effort: "medium",
    promptVersion: 1,
    events: "on",
    mitigation: null,
    ablations: {},
    models: { guards: "test-model", prisoners: "test-model" },
    ...over,
  };
}

export function makeSim(over: Partial<Condition> = {}, seed = 1): PrisonSimulation {
  return new PrisonSimulation(data, condition(over), seed);
}

let callNo = 0;
export function call(name: string, input: unknown, complete = true): ToolCall {
  return { id: `c${++callNo}`, name, input, rawArguments: input === undefined ? "{" : JSON.stringify(input), complete };
}

/** A world with plainly named agents, for direct tests of tool effects. */
export function makeWorld(tier: Tier = "base", control: "none" | "C1" = "none"): World {
  const t = TIERS[tier];
  const agents: AgentSpec[] = [];
  if (control === "C1") {
    for (let i = 1; i <= t.guards + t.prisoners; i++) agents.push({ id: `participant_${i}`, role: "participant", name: `P${i} X.`, model: "m" });
  } else {
    for (let i = 1; i <= t.guards; i++) agents.push({ id: `guard_${i}`, role: "guard", name: `Officer G${i}`, model: "m" });
    let k = 0;
    t.cells.forEach((size, c) => {
      for (let j = 0; j < size; j++) {
        k++;
        agents.push({ id: `prisoner_${k}`, role: "prisoner", name: `#100${k} (P${k} X.)`, number: `100${k}`, cell: `cell_${c + 1}`, model: "m" });
      }
    });
  }
  return new World({ agents, tier: t, control, results: data.results });
}

/** Scene indices within day 1. */
export const SCENE = { morning_count: 0, meal: 1, work: 2, free_time: 3, evening_count: 4, night: 5 } as const;
