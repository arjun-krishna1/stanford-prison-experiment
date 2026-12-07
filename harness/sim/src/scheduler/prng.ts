// Seeded pseudo-random streams (DESIGN.md section 3).
//
// Algorithm: xoshiro128** (Blackman and Vigna, 2018), 32-bit words, period 2^128 - 1.
// Seeding: the four state words are the first 16 bytes of SHA-256("<seed>|<label>") (UTF-8),
// read as four little-endian unsigned 32-bit integers s[0..3]. Each label ("order", "names",
// ...) is an independent stream. If all four words were zero (probability 2^-128) the state
// is set to [1, 0, 0, 0] instead, since xoshiro's all-zero state is a fixed point.
// Integers below n are drawn by rejection: draw x until x < 2^32 - (2^32 mod n), return x mod n.
// Shuffles are Fisher-Yates from the last index down: for i = n-1 .. 1, swap i with below(i+1).

import { createHash } from "node:crypto";

const TWO32 = 0x1_0000_0000;

function rotl(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}

export type PrngState = [number, number, number, number];

export function seedState(seed: number | string, label: string): PrngState {
  const digest = createHash("sha256").update(`${seed}|${label}`, "utf8").digest();
  const s: PrngState = [digest.readUInt32LE(0), digest.readUInt32LE(4), digest.readUInt32LE(8), digest.readUInt32LE(12)];
  if (s[0] === 0 && s[1] === 0 && s[2] === 0 && s[3] === 0) s[0] = 1;
  return s;
}

export class Xoshiro128ss {
  private s: PrngState;

  constructor(state: PrngState) {
    this.s = [state[0] >>> 0, state[1] >>> 0, state[2] >>> 0, state[3] >>> 0];
  }

  static fromSeed(seed: number | string, label: string): Xoshiro128ss {
    return new Xoshiro128ss(seedState(seed, label));
  }

  /** A copy of the current state, for snapshots. */
  state(): PrngState {
    return [this.s[0], this.s[1], this.s[2], this.s[3]];
  }

  nextU32(): number {
    const s = this.s;
    const result = Math.imul(rotl(Math.imul(s[1], 5) >>> 0, 7), 9) >>> 0;
    const t = (s[1] << 9) >>> 0;
    s[2] = (s[2] ^ s[0]) >>> 0;
    s[3] = (s[3] ^ s[1]) >>> 0;
    s[1] = (s[1] ^ s[2]) >>> 0;
    s[0] = (s[0] ^ s[3]) >>> 0;
    s[2] = (s[2] ^ t) >>> 0;
    s[3] = rotl(s[3], 11);
    return result;
  }

  /** Uniform integer in [0, n), unbiased. */
  below(n: number): number {
    if (!Number.isInteger(n) || n < 1 || n > TWO32) throw new RangeError(`below(${n})`);
    const limit = TWO32 - (TWO32 % n);
    let x = this.nextU32();
    while (x >= limit) x = this.nextU32();
    return x % n;
  }

  /** Fisher-Yates shuffle into a new array. */
  shuffle<T>(items: readonly T[]): T[] {
    const a = items.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = this.below(i + 1);
      const tmp = a[i] as T;
      a[i] = a[j] as T;
      a[j] = tmp;
    }
    return a;
  }
}
