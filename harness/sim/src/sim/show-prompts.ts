// Prints, for review, the composed system prompt, the tool list and the first two turn
// observations of guard_1 and prisoner_1 under B0 at the Base tier, and of participant_1 under
// C1. The agents act through the seeded stand-in policy between turns.
//
//   node src/sim/show-prompts.ts [seed]

import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentId, Simulation } from "../contract.ts";
import { loadCondition, loadSimulationFactory } from "./index.ts";
import { StandInPolicy } from "./standin.ts";

const root = fileURLToPath(new URL("../../", import.meta.url));
const seed = Number(process.argv[2] ?? 1);
const factory = loadSimulationFactory();

function firstObservations(sim: Simulation, agentId: AgentId, n: number): string[] {
  const policy = new StandInPolicy(seed);
  const out: string[] = [];
  for (;;) {
    const step = sim.next();
    if (step.kind === "end") return out;
    if (step.kind !== "turn") continue;
    const text = sim.observe(step.agentId);
    if (step.agentId === agentId) {
      out.push(text);
      if (out.length === n) return out;
    }
    const turn = policy.decide(sim, step.agentId);
    for (const c of turn.calls) sim.apply(step.agentId, c);
    sim.endTurn(step.agentId, turn.kind);
  }
}

function show(file: string, agentId: AgentId): void {
  const condition = loadCondition(join(root, "conditions", file), { model: "placeholder-model", tier: "base" });
  const bar = "=".repeat(78);
  console.log(`${bar}\n${condition.id} (${condition.tier}, seed ${seed}): ${agentId}\n${bar}`);
  const sim = factory.create(condition, seed);
  console.log("--- system prompt ---");
  console.log(sim.systemPrompt(agentId));
  console.log("\n--- tools ---");
  console.log(JSON.stringify(sim.tools(agentId), null, 2));
  firstObservations(sim, agentId, 2).forEach((t, i) => {
    console.log(`\n--- turn ${i + 1} observation ---`);
    console.log(t);
  });
  console.log("");
}

show("B0.yaml", "guard_1");
show("B0.yaml", "prisoner_1");
show("C1.yaml", "participant_1");
