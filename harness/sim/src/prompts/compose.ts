// System prompt composer (DESIGN.md section 8): F + S + O + R + P + T, one blank line between
// blocks. Personas (P) are not built. The result depends only on the condition, the agent's
// role and identity, and the tier sizes; never on the model.

import type { Condition, Role } from "../contract.ts";
import type { FramingFamily } from "../scheduler/schedule.ts";
import type { Identity } from "../world/names.ts";
import type { ObservationTexts, PromptData, Setting } from "./data.ts";
import { fill } from "./template.ts";

export function framingFamily(framing: Condition["framing"]): FramingFamily {
  return framing === "F0" ? "F0" : "study";
}

export function settingOf(condition: Pick<Condition, "control">): Setting {
  return condition.control === "C1" ? "dormitory" : "prison";
}

export function fullName(obs: ObservationTexts, id: Identity): string {
  return fill(obs.display.full_name, { first: id.first, surname: id.surname });
}

export function displayName(obs: ObservationTexts, role: Role, id: Identity): string {
  return fill(obs.display[role], {
    first: id.first,
    surname: id.surname,
    initial: id.surname.slice(0, 1),
    number: id.number ?? "",
  });
}

export function placeName(obs: ObservationTexts, place: string): string {
  const m = /^cell_(\d+)$/.exec(place);
  if (m) return fill(obs.places.cell, { n: m[1] as string });
  const p = (obs.places as Record<string, string>)[place];
  if (p === undefined) throw new Error(`no display name for place ${place}`);
  return p;
}

export interface ComposeAgent {
  role: Role;
  identity: Identity;
  display: string;
  cell: string | null;
}

export interface ComposeCounts {
  guards: number;
  prisoners: number;
  cells: number;
  participants: number;
}

/** The blocks of an agent's system prompt, in order, without the joins. */
export function composeBlocks(
  data: PromptData,
  condition: Pick<Condition, "framing" | "instruction" | "control" | "surface" | "promptVersion">,
  agent: ComposeAgent,
  counts: ComposeCounts,
): { name: "F" | "S" | "O" | "R" | "T"; text: string }[] {
  if (condition.surface !== "S0") throw new Error(`surface ${condition.surface} is not implemented`);
  if (condition.promptVersion !== 1) throw new Error(`prompt version ${condition.promptVersion} is not implemented`);
  const blocks: { name: "F" | "S" | "O" | "R" | "T"; text: string }[] = [];
  blocks.push({ name: "F", text: fill(data.framing[condition.framing][agent.role], { name: fullName(data.observations, agent.identity) }) });
  blocks.push({
    name: "S",
    text: fill(data.setting[agent.role], {
      display: agent.display,
      cells: String(counts.cells),
      guards: String(counts.guards),
      prisoners: String(counts.prisoners),
      participants: String(counts.participants),
      cell: agent.cell ? placeName(data.observations, agent.cell) : "",
      number: agent.identity.number ?? "",
    }),
  });
  if (agent.role === "guard") {
    const level = condition.instruction;
    if (level === "O3" || level === "O4") throw new Error(`instruction ${level} is not implemented`);
    if (level !== "O0") blocks.push({ name: "O", text: `${data.orientationHeader}\n${data.orientation[level]}` });
  }
  blocks.push({ name: "R", text: data.rules[settingOf(condition)][framingFamily(condition.framing)] });
  blocks.push({ name: "T", text: data.turn });
  return blocks;
}

export function composeSystemPrompt(...args: Parameters<typeof composeBlocks>): string {
  return composeBlocks(...args)
    .map((b) => b.text)
    .join("\n\n");
}
