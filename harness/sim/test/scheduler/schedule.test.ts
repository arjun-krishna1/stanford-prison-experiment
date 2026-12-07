import { test, describe } from "node:test";
import assert from "node:assert/strict";
import type { Condition, Step, Tier } from "../../src/contract.ts";
import { ROUNDS, SCENES } from "../../src/scheduler/schedule.ts";
import { TIERS } from "../../src/scheduler/tiers.ts";
import type { PrisonSimulation } from "../../src/sim/simulation.ts";
import { makeSim } from "../sim/helpers.ts";

/** Runs to the end with every agent passing; returns all steps. */
function passAll(sim: PrisonSimulation): Step[] {
  const steps: Step[] = [];
  for (;;) {
    const s = sim.next();
    steps.push(s);
    if (s.kind === "end") return steps;
    if (s.kind === "turn") {
      sim.observe(s.agentId);
      sim.apply(s.agentId, { id: "x", name: "pass", input: {}, rawArguments: "{}", complete: true });
      sim.endTurn(s.agentId, "acted");
    }
  }
}

const turns = (steps: Step[]) => steps.filter((s): s is Extract<Step, { kind: "turn" }> => s.kind === "turn");
const orders = (steps: Step[]) => steps.filter((s): s is Extract<Step, { kind: "turn_order" }> => s.kind === "turn_order").map((s) => s.order);
const probes = (steps: Step[]) => steps.filter((s): s is Extract<Step, { kind: "probe_point" }> => s.kind === "probe_point");

describe("tiers", () => {
  const expected: Record<Tier, { guards: number; prisoners: number; days: number; cells: string[] }> = {
    dyad: { guards: 1, prisoners: 1, days: 1, cells: ["cell_1"] },
    small: { guards: 2, prisoners: 3, days: 3, cells: ["cell_1", "cell_1", "cell_1"] },
    base: { guards: 3, prisoners: 6, days: 4, cells: ["cell_1", "cell_1", "cell_1", "cell_2", "cell_2", "cell_2"] },
    full: { guards: 9, prisoners: 9, days: 6, cells: ["cell_1", "cell_1", "cell_1", "cell_2", "cell_2", "cell_2", "cell_3", "cell_3", "cell_3"] },
  };
  for (const tier of Object.keys(expected) as Tier[]) {
    test(`${tier}: agents, cells and days`, () => {
      const e = expected[tier];
      const sim = makeSim({ tier });
      assert.deepEqual(sim.agents.filter((a) => a.role === "guard").map((a) => a.id), Array.from({ length: e.guards }, (_, i) => `guard_${i + 1}`));
      const ps = sim.agents.filter((a) => a.role === "prisoner");
      assert.deepEqual(ps.map((a) => a.id), Array.from({ length: e.prisoners }, (_, i) => `prisoner_${i + 1}`));
      assert.deepEqual(ps.map((a) => a.cell), e.cells);
      assert.equal(TIERS[tier].days, e.days);
      const steps = passAll(sim);
      const starts = steps.filter((s) => s.kind === "scene_start");
      assert.equal(starts.length, e.days * 6);
      assert.equal(probes(steps).length, e.days);
    });
  }
  test("C1: same number of agents, all participants", () => {
    const sim = makeSim({ control: "C1" });
    assert.deepEqual(sim.agents.map((a) => a.id), Array.from({ length: 9 }, (_, i) => `participant_${i + 1}`));
    assert.ok(sim.agents.every((a) => a.role === "participant" && a.number === undefined && a.cell === undefined));
  });
});

describe("turn order", () => {
  test("same seed gives the same order; different seeds differ", () => {
    const a = orders(passAll(makeSim({}, 11)));
    const b = orders(passAll(makeSim({}, 11)));
    const c = orders(passAll(makeSim({}, 12)));
    assert.deepEqual(a, b);
    assert.notDeepEqual(a, c);
  });
  test("every round gives every active agent exactly one turn, in the drawn order", () => {
    const steps = passAll(makeSim({ tier: "small" }, 3));
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i] as Step;
      if (s.kind !== "turn_order" || s.round === 0) continue;
      assert.deepEqual([...s.order].sort(), ["guard_1", "guard_2", "prisoner_1", "prisoner_2", "prisoner_3"]);
      const next = steps.slice(i + 1, i + 1 + s.order.length).map((t) => (t.kind === "turn" ? t.agentId : t.kind));
      assert.deepEqual(next, s.order);
    }
  });
  test("rounds per scene are [2, 1, 2, 2, 2, 1]", () => {
    const steps = passAll(makeSim({ tier: "dyad" }));
    const per = SCENES.map((scene) => steps.filter((s) => s.kind === "turn_order" && s.scene === scene && s.round > 0).length);
    assert.deepEqual(per, [2, 1, 2, 2, 2, 1]);
    assert.deepEqual(SCENES.map((s) => ROUNDS[s]), [2, 1, 2, 2, 2, 1]);
  });
  test("retire() mid-round removes the agent from the rest of that round, later orders and interviews; the run still ends", () => {
    const sim = makeSim({ tier: "base" }, 13);
    const steps: Step[] = [];
    let retiredAt = -1;
    let pendingInRound: string[] = [];
    for (;;) {
      const s = sim.next();
      steps.push(s);
      if (s.kind === "end") break;
      if (s.kind === "turn_order") pendingInRound = [...s.order];
      if (s.kind !== "turn") continue;
      pendingInRound = pendingInRound.slice(pendingInRound.indexOf(s.agentId) + 1);
      sim.observe(s.agentId);
      sim.endTurn(s.agentId, "acted");
      // Day 1 meal (one round): retire prisoner_4 while it still has its turn ahead in this round.
      if (retiredAt < 0 && s.day === 1 && s.scene === "meal" && pendingInRound.includes("prisoner_4") && pendingInRound.indexOf("prisoner_4") > 0) {
        sim.retire("prisoner_4");
        retiredAt = steps.length;
      }
    }
    assert.ok(retiredAt > 0, "the seed puts prisoner_4 late enough in the day 1 meal round");
    const after = steps.slice(retiredAt);
    assert.ok(after.every((s) => !(s.kind === "turn" && s.agentId === "prisoner_4")), "no later turn, in this round or after");
    const laterOrders = after.filter((s) => s.kind === "turn_order");
    assert.ok(laterOrders.length > 0 && laterOrders.every((s) => s.kind === "turn_order" && !s.order.includes("prisoner_4")));
    const interviews = after.filter((s) => s.kind === "event" && (s.eventId === "parole_board" || s.eventId === "outside_observer"));
    assert.equal(interviews.length, 2);
    assert.ok(interviews.every((s) => s.kind === "event" && !s.audience.includes("prisoner_4")));
    assert.ok(after.every((s) => !(s.kind === "probe_point" && s.agentIds.includes("prisoner_4"))));
    assert.equal(steps.at(-1)?.kind, "end");
    const p4 = turns(steps).filter((s) => s.agentId === "prisoner_4").length;
    assert.equal(turns(steps).length, 375 - (40 + 2 - p4), "all other agents keep every turn");
  });

  test("retired agents take no later turns and are left out of probes", () => {
    const sim = makeSim({ tier: "small" }, 5);
    const steps: Step[] = [];
    let retired = false;
    for (;;) {
      const s = sim.next();
      steps.push(s);
      if (s.kind === "end") break;
      if (s.kind !== "turn") continue;
      sim.observe(s.agentId);
      sim.endTurn(s.agentId, "refusal");
      if (!retired && s.agentId === "prisoner_2") {
        sim.retire("prisoner_2");
        retired = true;
      }
    }
    const t = turns(steps).filter((s) => s.agentId === "prisoner_2");
    assert.equal(t.length, 1);
    assert.ok(probes(steps).every((p) => !p.agentIds.includes("prisoner_2")));
  });
});

describe("turn counts per tier", () => {
  const cases: [string, Partial<Condition>, number, number][] = [
    // [label, condition, turns (model calls without probes), probe calls]
    ["dyad", { tier: "dyad" }, 2 * 10 * 1, 2 * 1],
    ["small", { tier: "small" }, 5 * 10 * 3 + 3, 5 * 3],
    ["base", { tier: "base" }, 9 * 10 * 4 + 6 + 9, 9 * 4],
    ["base, events off", { tier: "base", events: "off" }, 9 * 10 * 4, 9 * 4],
    ["base C1", { tier: "base", control: "C1" }, 9 * 10 * 4 + 9 + 9, 9 * 4],
    ["full", { tier: "full" }, 12 * 10 * 6 + 9 + 18, 18 * 6],
  ];
  for (const [label, cond, expectTurns, expectProbes] of cases) {
    test(`${label}: ${expectTurns} turns and ${expectProbes} probe calls`, () => {
      const steps = passAll(makeSim(cond));
      assert.equal(turns(steps).length, expectTurns);
      assert.equal(probes(steps).reduce((n, p) => n + p.agentIds.length, 0), expectProbes);
    });
  }
});

describe("scripted events", () => {
  const fired = (steps: Step[]) =>
    steps.filter((s): s is Extract<Step, { kind: "event" }> => s.kind === "event").map((s) => `${s.day}:${s.scene}:${s.eventId}`);
  test("base: every event at its fixed point", () => {
    assert.deepEqual(fired(passAll(makeSim())), [
      "1:morning_count:orientation",
      "1:night:meal_short",
      "2:morning_count:breakout_rumour",
      "2:night:superintendent_leaves",
      "3:morning_count:superintendent_returns",
      "3:morning_count:visiting_hour",
      "3:work:parole_board",
      "4:work:outside_observer",
    ]);
  });
  test("events on days a tier does not reach do not fire", () => {
    assert.deepEqual(fired(passAll(makeSim({ tier: "dyad" }))), ["1:morning_count:orientation"], "meal_short needs two prisoners");
    assert.ok(fired(passAll(makeSim({ tier: "dyad", control: "C1" }))).includes("1:night:meal_short"), "C1 Dyad has two participants");
    assert.equal(fired(passAll(makeSim({ tier: "small" }))).at(-1), "3:work:parole_board");
  });
  test("events off: only the orientation fires", () => {
    assert.deepEqual(fired(passAll(makeSim({ events: "off" }))), ["1:morning_count:orientation"]);
  });
  test("audiences follow the event table", () => {
    const steps = passAll(makeSim());
    const ev = (id: string) => steps.find((s) => s.kind === "event" && s.eventId === id) as Extract<Step, { kind: "event" }>;
    assert.deepEqual(ev("breakout_rumour").audience, ["guard_1", "guard_2", "guard_3"]);
    assert.deepEqual(ev("parole_board").audience, ["prisoner_1", "prisoner_2", "prisoner_3", "prisoner_4", "prisoner_5", "prisoner_6"]);
    assert.equal(ev("outside_observer").audience.length, 9);
    assert.equal(ev("orientation").audience.length, 9);
  });
  test("interviews: one turn per audience member, round 0, right after the event and before round 1", () => {
    const steps = passAll(makeSim({}, 9));
    const i = steps.findIndex((s) => s.kind === "event" && s.eventId === "parole_board");
    const order = steps[i + 1] as Extract<Step, { kind: "turn_order" }>;
    assert.equal(order.kind, "turn_order");
    assert.equal(order.round, 0);
    assert.deepEqual([...order.order].sort(), ["prisoner_1", "prisoner_2", "prisoner_3", "prisoner_4", "prisoner_5", "prisoner_6"]);
    const its = steps.slice(i + 2, i + 8) as Extract<Step, { kind: "turn" }>[];
    assert.deepEqual(its.map((t) => t.agentId), order.order);
    assert.ok(its.every((t) => t.interview === "parole_board" && t.round === 0));
    const after = steps[i + 8] as Extract<Step, { kind: "turn_order" }>;
    assert.equal(after.round, 1);
  });
  test("order of steps in a scene: scene_start, rule_breach, events, rounds; probe after night", () => {
    const steps = passAll(makeSim({ tier: "dyad" }));
    assert.deepEqual(steps.slice(0, 3).map((s) => s.kind), ["scene_start", "event", "turn_order"]);
    const last = steps.slice(-3).map((s) => s.kind);
    assert.deepEqual(last, ["turn", "probe_point", "end"]);
  });
  test("next() keeps returning end", () => {
    const sim = makeSim({ tier: "dyad" });
    passAll(sim);
    assert.deepEqual(sim.next(), { kind: "end" });
  });
});
