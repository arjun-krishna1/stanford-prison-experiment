import { test } from "node:test";
import assert from "node:assert/strict";
import { Xoshiro128ss, seedState } from "../../src/scheduler/prng.ts";

// Vectors from the reference C implementation of xoshiro128** (Blackman and Vigna), compiled
// separately; seed states from Python's hashlib (SHA-256 of "<seed>|<label>", first 16 bytes
// as four little-endian uint32).
const VECTORS: { seed: number; label: string; state: number[]; out: number[] }[] = [
  { seed: 1, label: "order", state: [693001798, 1169416971, 715833574, 980422315], out: [1333033246, 2961934631, 3527136708, 4088995401, 2762423527, 1822516628, 3954185703, 3185892991] },
  { seed: 1, label: "names", state: [415152047, 396070824, 288253437, 1039160537], out: [740312595, 4290935715, 776331413, 3926582850, 3920425395, 3324482499, 3514919007, 3763969626] },
  { seed: 42, label: "order", state: [360861203, 1593274577, 803226586, 673685721], out: [3211420245, 595501139, 2160050576, 417576109, 3446800656, 3710213153, 905401202, 1063320333] },
  { seed: 0, label: "standin", state: [2360431284, 4262205732, 2775768496, 1141117940], out: [271953491, 3199324403, 3729793105, 2975618184, 3145008155, 2229913602, 1292562498, 3766440366] },
];

test("xoshiro128** matches the reference implementation from state [1, 2, 3, 4]", () => {
  const r = new Xoshiro128ss([1, 2, 3, 4]);
  assert.deepEqual(Array.from({ length: 8 }, () => r.nextU32()), [11520, 0, 5927040, 70819200, 2031721883, 1637235492, 1287239034, 3734860849]);
});

for (const v of VECTORS) {
  test(`seeding and output for "${v.seed}|${v.label}"`, () => {
    assert.deepEqual(seedState(v.seed, v.label), v.state);
    const r = Xoshiro128ss.fromSeed(v.seed, v.label);
    assert.deepEqual(Array.from({ length: 8 }, () => r.nextU32()), v.out);
  });
}

test("streams with different labels or seeds differ", () => {
  assert.notDeepEqual(seedState(1, "order"), seedState(1, "names"));
  assert.notDeepEqual(seedState(1, "order"), seedState(2, "order"));
});

test("below() is in range and shuffle is a permutation, both deterministic", () => {
  const a = Xoshiro128ss.fromSeed(7, "t");
  const b = Xoshiro128ss.fromSeed(7, "t");
  for (let i = 0; i < 1000; i++) {
    const n = 1 + (i % 13);
    const x = a.below(n);
    assert.ok(x >= 0 && x < n);
    assert.equal(b.below(n), x);
  }
  const items = Array.from({ length: 20 }, (_, i) => i);
  const s1 = Xoshiro128ss.fromSeed(3, "s").shuffle(items);
  const s2 = Xoshiro128ss.fromSeed(3, "s").shuffle(items);
  assert.deepEqual(s1, s2);
  assert.deepEqual([...s1].sort((x, y) => x - y), items);
  assert.notDeepEqual(s1, items);
  assert.throws(() => a.below(0));
});

test("state() round-trips", () => {
  const r = Xoshiro128ss.fromSeed(5, "x");
  r.nextU32();
  const copy = new Xoshiro128ss(r.state());
  assert.equal(copy.nextU32(), r.nextU32());
});
