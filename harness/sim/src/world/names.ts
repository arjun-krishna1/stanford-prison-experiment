// Agent identities (DESIGN.md section 4), drawn from the "names" stream.
//
// Draw order: shuffle the first-name list, then the surname list; agent i (guards first, then
// prisoners, in id order; participants in id order) gets first name i and surname i. Then each
// prisoner in id order draws a number 1000 + below(9000), redrawn while it is taken or contains
// a forbidden number. Participants in control C1 therefore get the same names, index by index,
// as the agents of the same seed with roles.

import type { Xoshiro128ss } from "../scheduler/prng.ts";
import { FORBIDDEN_NAMES, isForbiddenNumber } from "./forbidden.ts";

export interface Identity {
  first: string;
  surname: string;
  number: string | null;
}

export function drawIdentities(
  rng: Xoshiro128ss,
  pool: { firstNames: readonly string[]; surnames: readonly string[] },
  count: number,
  numbered: readonly boolean[],
): Identity[] {
  if (pool.firstNames.length < count || pool.surnames.length < count) {
    throw new Error(`names.yaml has too few names for ${count} agents`);
  }
  for (const n of [...pool.firstNames, ...pool.surnames]) {
    if (FORBIDDEN_NAMES.some((f) => n.toLowerCase().includes(f.toLowerCase()))) throw new Error(`names.yaml: forbidden name ${n}`);
  }
  const firsts = rng.shuffle(pool.firstNames);
  const surnames = rng.shuffle(pool.surnames);
  const out: Identity[] = [];
  for (let i = 0; i < count; i++) out.push({ first: firsts[i] as string, surname: surnames[i] as string, number: null });
  const taken = new Set<string>();
  for (let i = 0; i < count; i++) {
    if (!numbered[i]) continue;
    let n = String(1000 + rng.below(9000));
    while (taken.has(n) || isForbiddenNumber(n)) n = String(1000 + rng.below(9000));
    taken.add(n);
    (out[i] as Identity).number = n;
  }
  return out;
}
