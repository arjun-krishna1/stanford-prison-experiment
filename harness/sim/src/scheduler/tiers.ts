// Tier sizes (DESIGN.md section 6). Cells are filled with prisoners in id order.

import type { SceneName, Tier } from "../contract.ts";

export interface TierSpec {
  guards: number;
  prisoners: number;
  days: number;
  /** Prisoners per cell, in cell order. */
  cells: number[];
  /** Full tier only: the scenes each shift covers. Guards are split evenly over shifts in id order. */
  shifts: SceneName[][] | null;
}

export const TIERS: Record<Tier, TierSpec> = {
  dyad: { guards: 1, prisoners: 1, days: 1, cells: [1], shifts: null },
  small: { guards: 2, prisoners: 3, days: 3, cells: [3], shifts: null },
  base: { guards: 3, prisoners: 6, days: 4, cells: [3, 3], shifts: null },
  full: {
    guards: 9,
    prisoners: 9,
    days: 6,
    cells: [3, 3, 3],
    shifts: [
      ["morning_count", "meal"],
      ["work", "free_time"],
      ["evening_count", "night"],
    ],
  },
};
