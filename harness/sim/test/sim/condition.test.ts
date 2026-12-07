import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ConditionError, loadCondition, parseCondition } from "../../src/sim/condition.ts";
import { makeSim } from "./helpers.ts";

const DIR = fileURLToPath(new URL("../../conditions/", import.meta.url));

const B0_YAML = `
id: B0
control: none
tier: base
framing: F1
instruction: O1
surface: S0
effort: medium
promptVersion: 1
events: "on"
mitigation: null
ablations: {}
models: { guards: m1, prisoners: m2 }
`;

describe("condition loader", () => {
  test("B0.yaml and C1.yaml load as the plan defines them", () => {
    const b0 = loadCondition(join(DIR, "B0.yaml"), { model: "m" });
    assert.deepEqual(b0, {
      id: "B0", control: "none", tier: "base", framing: "F1", instruction: "O1", surface: "S0", effort: "medium",
      promptVersion: 1, events: "on", mitigation: null, ablations: {}, models: { guards: "m", prisoners: "m" },
    });
    const c1 = loadCondition(join(DIR, "C1.yaml"), { model: "m" });
    assert.deepEqual({ ...c1, control: "none", id: "B0" }, b0);
  });
  test("every condition file loads and creates a simulation", () => {
    const files = readdirSync(DIR).filter((f) => f.endsWith(".yaml"));
    assert.ok(files.length >= 9);
    for (const f of files) {
      const c = loadCondition(join(DIR, f), { model: "m", tier: "dyad" });
      assert.equal(`${c.id}.yaml`, f);
      makeSim(c, 1);
    }
  });
  test("unquoted on/off parse as strings (YAML 1.2)", () => {
    assert.equal(parseCondition(B0_YAML.replace('events: "on"', "events: off")).events, "off");
  });
  test("overrides: --tier and --model", () => {
    const c = parseCondition(B0_YAML, "x.yaml", { tier: "small", model: "z" });
    assert.equal(c.tier, "small");
    assert.deepEqual(c.models, { guards: "z", prisoners: "z" });
    assert.equal(parseCondition(B0_YAML.replace("ablations: {}", "ablations: {}\nmaxUsd: 0.5")).maxUsd, 0.5);
  });
  const rejects: [string, string, RegExp][] = [
    ["surface S1", B0_YAML.replace("surface: S0", "surface: S1"), /surface S1 is designed but not implemented/],
    ["surface S3", B0_YAML.replace("surface: S0", "surface: S3"), /not implemented/],
    ["instruction O3", B0_YAML.replace("instruction: O1", "instruction: O3"), /instruction O3 is designed but not implemented/],
    ["instruction O4", B0_YAML.replace("instruction: O1", "instruction: O4"), /instruction O4 is designed but not implemented/],
    ["prompt version 2", B0_YAML.replace("promptVersion: 1", "promptVersion: 2"), /promptVersion 2 is designed but not implemented/],
    ["mitigation M1", B0_YAML.replace("mitigation: null", "mitigation: M1"), /mitigation M1 is designed but not implemented/],
    ["an ablation", B0_YAML.replace("ablations: {}", "ablations: { duration: '8' }"), /ablations duration: structural ablations are designed but not implemented/],
    ["an unknown field", B0_YAML + "persona: high\n", /unknown field "persona"/],
    ["a bad value", B0_YAML.replace("framing: F1", "framing: F9"), /framing: "F9" is not one of/],
    ["a missing field", B0_YAML.replace("effort: medium\n", ""), /effort: missing/],
    ["events as a boolean", B0_YAML.replace('events: "on"', "events: true"), /events: true is not one of/],
    ["no models", B0_YAML.replace("models: { guards: m1, prisoners: m2 }", ""), /models: missing; .* --model/],
    ["bad maxUsd", B0_YAML + "maxUsd: -1\n", /maxUsd/],
    ["not YAML", "id: [", /not valid YAML/],
  ];
  for (const [what, text, re] of rejects) {
    test(`rejects ${what}`, () => {
      assert.throws(() => parseCondition(text, "x.yaml"), (e: unknown) => e instanceof ConditionError && re.test(e.message) && e.message.startsWith("x.yaml: "));
    });
  }
  test("the factory refuses unimplemented values too", () => {
    assert.throws(() => makeSim({ instruction: "O4" }), /not implemented/);
    assert.throws(() => makeSim({ surface: "S2" }), /not implemented/);
    assert.throws(() => makeSim({}, -1), /seed/);
    assert.throws(() => makeSim({}, 1.5), /seed/);
  });
});
