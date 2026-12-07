// The fixed day plan (DESIGN.md section 6). Pure data and helpers; the step sequence itself is
// driven by src/sim/simulation.ts, which owns the cursor so that it can be snapshotted.

import type { Role, SceneName } from "../contract.ts";

export const SCENES: readonly SceneName[] = ["morning_count", "meal", "work", "free_time", "evening_count", "night"];
export const ROUNDS: Readonly<Record<SceneName, number>> = {
  morning_count: 2,
  meal: 1,
  work: 2,
  free_time: 2,
  evening_count: 2,
  night: 1,
};
export const COUNT_SCENES: readonly SceneName[] = ["morning_count", "evening_count"];

export type FramingFamily = "F0" | "study";

export interface EventSpec {
  id: string;
  day: number;
  scene: SceneName;
  /** Fires even when the condition has `events: off`. */
  always: boolean;
  interview: boolean;
  /** Text per role and framing family. A role without a text is not in the audience. */
  texts: Partial<Record<Role, Record<FramingFamily, string>>>;
}

export function sceneAt(index: number): { day: number; scene: SceneName } {
  return { day: Math.floor(index / SCENES.length) + 1, scene: SCENES[index % SCENES.length] as SceneName };
}

/** Events that fire at the start of (day, scene), in table order. */
export function eventsAt(events: readonly EventSpec[], day: number, scene: SceneName, eventsOn: boolean): EventSpec[] {
  return events.filter((e) => e.day === day && e.scene === scene && (eventsOn || e.always));
}
