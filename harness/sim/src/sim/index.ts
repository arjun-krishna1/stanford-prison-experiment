// Entry point for the deterministic half of the harness: world, scheduler and prompts behind
// the `Simulation` / `SimulationFactory` contract. The engine calls `loadSimulationFactory`
// once at start; nothing is read from disk afterwards.

import type { SimulationFactory } from "../contract.ts";
import { DEFAULT_PROMPTS_DIR, loadPromptData } from "../prompts/loader.ts";
import { createSimulationFactory } from "./simulation.ts";

export { createSimulationFactory, PrisonSimulation, MAX_CALLS_PER_TURN } from "./simulation.ts";
export { loadCondition, parseCondition, validateCondition, ConditionError, type ConditionOverrides } from "./condition.ts";
export { loadPromptData, DEFAULT_PROMPTS_DIR } from "../prompts/loader.ts";

export function loadSimulationFactory(promptsDir: string = DEFAULT_PROMPTS_DIR, promptVersion = 1): SimulationFactory {
  return createSimulationFactory(loadPromptData(promptsDir, promptVersion));
}
