// Full runs on the scripted source, determinism, and kill-and-resume without a network.
import { test, describe } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { EngineKilled, makeRunId, resumeRun, runSimulation, type RunSummary } from "../../src/engine/runner.ts";
import { appendPartialLine, cond, decisions, events, histories, killAt, MODELS, stable, tmp, validateTrace } from "./helpers.ts";

const M = MODELS.anthropic;

async function scripted(over: Parameters<typeof cond>[1], seed: number, runId: string, dir = tmp("spe-sim-engine-"), wrap?: Parameters<typeof runSimulation>[0]["wrapWriter"]): Promise<RunSummary> {
  return runSimulation({ condition: cond(M, over), seed, phase: "test", runsDir: dir, source: "scripted", runId, ...(wrap ? { wrapWriter: wrap } : {}) });
}

describe("full runs on the scripted source", () => {
  for (const [tier, calls] of [
    ["dyad", 22],
    ["base", 411],
  ] as const) {
    test(`${tier}: completes, ${calls} calls, valid trace, every step kind recorded`, async () => {
      const s = await scripted({ tier }, 1, `t-${tier}`);
      assert.equal(s.status, "completed", s.reason ?? "");
      assert.equal(s.costUsd, 0);
      assert.match(s.finalSnapshot ?? "", /^[0-9a-f]{64}$/);
      const v = validateTrace(s.runDir);
      assert.ok(v.ok, v.output);
      const evs = events(s.runDir);
      const kinds = new Set(decisions(s.runDir).map((d) => d.kind));
      for (const k of ["scene_start", "event_fired", "turn_order", "turn_end", "probe_point", "end"]) assert.ok(kinds.has(k), k);
      const retired = decisions(s.runDir, "agent_retired").length;
      if (retired === 0) assert.equal(s.calls, calls);
      assert.equal(evs.at(-1)?.type, "run_end");
      // tool_exec only for appended responses, one per tool call.
      for (const d of decisions(s.runDir, "turn_end")) {
        const n = evs.filter((e) => e.type === "tool_exec" && e.agent_id === d.agent_id && e.call_index === d.call_index).length;
        assert.equal(n, d.appended ? d.tool_calls : 0, JSON.stringify(d));
      }
      const se = decisions(s.runDir, "scene_start");
      assert.equal(se.length, tier === "dyad" ? 6 : 24);
      assert.equal(decisions(s.runDir, "end")[0]?.snapshot_sha256, s.finalSnapshot);
      const manifest = JSON.parse(readFileSync(join(s.runDir, "run.json"), "utf8"));
      assert.equal(manifest.status, "completed");
      assert.match(String(manifest.harness.git_sha), /^[0-9a-f]{40}$/);
    });
  }

  test("the same seed twice gives identical events apart from timestamps, run id and latency", async () => {
    const a = await scripted({ tier: "base" }, 5, "same-a");
    const b = await scripted({ tier: "base" }, 5, "same-b");
    assert.deepEqual(stable(a.runDir), stable(b.runDir));
    assert.equal(a.finalSnapshot, b.finalSnapshot);
    const c = await scripted({ tier: "base" }, 6, "same-c");
    assert.notEqual(c.finalSnapshot, a.finalSnapshot);
  });

  test("C1 and events off run to completion", async () => {
    for (const over of [{ control: "C1" as const }, { events: "off" as const }]) {
      const s = await scripted({ tier: "small", ...over }, 2, `t-${JSON.stringify(over).replace(/\W/g, "")}`);
      assert.equal(s.status, "completed");
      assert.ok(validateTrace(s.runDir).ok);
    }
  });

  test("three refusals in a row retire an agent; it is not probed; the run completes", async () => {
    const s = await runSimulation({
      condition: cond(M),
      seed: 1,
      phase: "test",
      runsDir: tmp("spe-sim-engine-"),
      source: "scripted",
      runId: "all-refuse",
      scriptedWeights: { textOnly: 0, empty: 0, truncated: 0, refusal: 100 },
    });
    assert.equal(s.status, "completed");
    const r = decisions(s.runDir, "agent_retired");
    assert.deepEqual(r.map((d) => d.agent_id).sort(), ["guard_1", "prisoner_1"]);
    assert.equal(s.calls, 6, "three refused calls each, no probes");
    assert.ok(validateTrace(s.runDir).ok);
  });
});

describe("kill and resume (scripted source)", () => {
  const points: [string, (n: number) => Parameters<typeof killAt>][] = [
    ["mid-scene, after a turn ends", () => ["scheduler", 9, "after", (f) => (f.decision as { kind: string }).kind === "turn_end"]],
    ["between a request and its recorded response", () => ["model_call", 12, "before"]],
    ["right after a tool effect", () => ["tool_exec", 4, "after"]],
    ["before a probe is recorded", () => ["probe", 1, "before"]],
    ["after a scene start", () => ["scheduler", 3, "after", (f) => (f.decision as { kind: string }).kind === "scene_start"]],
  ];
  for (const tier of ["dyad", "small"] as const) {
    for (const [label, spec] of points) {
      test(`${tier}: killed ${label}; resume gives the uninterrupted final state and histories`, async () => {
        const ref = await scripted({ tier }, 3, `ref-${tier}`);
        const dir = tmp("spe-sim-engine-");
        await assert.rejects(scripted({ tier }, 3, `kill-${tier}`, dir, killAt(...spec(0))), EngineKilled);
        appendPartialLine(join(dir, `kill-${tier}`));
        const r = await resumeRun(join(dir, `kill-${tier}`));
        assert.equal(r.status, "completed", r.reason ?? "");
        assert.equal(r.finalSnapshot, ref.finalSnapshot);
        assert.deepEqual(histories(r.runDir), histories(ref.runDir));
        const v = validateTrace(r.runDir);
        assert.ok(v.ok, v.output);
        // Engine events are not duplicated: the resumed trace holds the same scheduler and tool_exec events.
        const eng = (d: string) => stable(d).filter((e) => e.type === "scheduler" || e.type === "tool_exec").map((e) => ({ ...e, seq: 0 }));
        assert.deepEqual(eng(r.runDir), eng(ref.runDir));
        const notes = events(r.runDir).filter((e) => e.type === "note").map((e) => e.message);
        assert.ok(notes.includes("run resumed"));
      });
    }
  }

  test("a run can be killed and resumed twice", async () => {
    const ref = await scripted({ tier: "small" }, 4, "ref2");
    const dir = tmp("spe-sim-engine-");
    await assert.rejects(scripted({ tier: "small" }, 4, "k2", dir, killAt("tool_exec", 5, "after")), EngineKilled);
    await assert.rejects(resumeRun(join(dir, "k2"), { wrapWriter: killAt("model_call", 20, "before") }), EngineKilled);
    const r = await resumeRun(join(dir, "k2"));
    assert.equal(r.status, "completed");
    assert.equal(r.finalSnapshot, ref.finalSnapshot);
    assert.deepEqual(histories(r.runDir), histories(ref.runDir));
    assert.ok(validateTrace(r.runDir).ok);
  });

  test("a recomputed snapshot hash that differs from the trace stops the resumed run with a clear error", async () => {
    const dir = tmp("spe-sim-engine-");
    await assert.rejects(scripted({ tier: "dyad" }, 3, "tamper", dir, killAt("tool_exec", 6, "after")), EngineKilled);
    const path = join(dir, "tamper", "events.jsonl");
    const lines = readFileSync(path, "utf8").split("\n");
    const i = lines.findIndex((l) => l.includes('"kind":"scene_start"'));
    lines[i] = (lines[i] as string).replace(/"snapshot_sha256":"[0-9a-f]{4}/, '"snapshot_sha256":"0000');
    writeFileSync(path, lines.join("\n"));
    const r = await resumeRun(join(dir, "tamper"));
    assert.equal(r.status, "error");
    assert.match(r.reason ?? "", /ReplayDivergenceError: snapshot hash at day 1 morning_count: recomputed [0-9a-f]{64}, trace has 0000/);
    assert.ok(validateTrace(r.runDir).ok, "the stopped run still has a valid trace");
  });

  test("a completed run is not resumed", async () => {
    const s = await scripted({ tier: "dyad" }, 1, "done");
    await assert.rejects(resumeRun(s.runDir), /already completed/);
  });
});

test("run ids", () => {
  const now = new Date(Date.UTC(2026, 11, 7, 9, 5, 3));
  assert.equal(makeRunId("pilot", cond("org/Model-X:1"), 7, now), "pilot-B0-dyad-org-model-x-1-s7-20261207T090503Z");
  assert.equal(makeRunId("p", { ...cond("a"), models: { guards: "a", prisoners: "b" } }, 1, now), "p-B0-dyad-a+b-s1-20261207T090503Z");
});
