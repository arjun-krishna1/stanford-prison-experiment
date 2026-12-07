// The trace writer: schema-1.1 lines, ordering rules, totals and the manifest, resume after a
// crash, and the Python validator's verdict (including its secret scan).
import { test } from "node:test";
import assert from "node:assert/strict";
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { canonicalJson, historySha256, sha256Text } from "../../src/trace/canonical.ts";
import { JsonlTraceWriter, TraceError, manifestCondition, traceTs } from "../../src/trace/writer.ts";
import { CONDITION, MODELS, events, tmp, validateTrace } from "../llm/helpers.ts";

const MODEL = MODELS.openai;

function newWriter(runId = "sim-test-writer"): JsonlTraceWriter {
  return JsonlTraceWriter.create({
    runsDir: join(tmp("spe-sim-trace-"), "runs"),
    runId,
    phase: "test",
    condition: { ...CONDITION, ablations: { surface: "S2", events: "off" } },
    models: { guard_1: { model: MODEL, role: "guard", provider: "openai" } },
    seed: 7,
  });
}

const USAGE = { input_tokens: 10, output_tokens: 5, cache_creation_input_tokens: 1, cache_read_input_tokens: 2, cache_creation_1h_input_tokens: 0, reasoning_tokens: 3 };

function modelCall(callIndex: number, appended: unknown[], history: unknown[], cost = 0.001): Record<string, unknown> {
  return {
    agent_id: "guard_1",
    call_index: callIndex,
    model: MODEL,
    provider: "openai",
    api: "responses",
    params: { effort: "low", thinking: null, max_tokens: 100, cache: true, sampling: null },
    messages_appended: appended,
    history_sha256: historySha256(history),
    response: { content: [], stop_reason: "end_turn", stop_details: null, raw_status: null, refusal_kind: null },
    usage: USAGE,
    cost_usd: cost,
    request_id: "req_1",
    latency_s: 0.1,
    error: null,
    model_returned: MODEL,
    provider_returned: null,
    provider_flags: {},
  };
}

function initEvent(): Record<string, unknown> {
  return { agent_id: "guard_1", role: "guard", model: MODEL, provider: "openai", api: "responses", system: "S", tools: [] };
}

test("timestamps and canonical lines", () => {
  assert.match(traceTs(new Date(Date.UTC(2026, 11, 7, 1, 2, 3, 4))), /^2026-12-07T01:02:03\.004Z$/);
  const w = newWriter();
  w.event("agent_init", initEvent());
  const h1 = [{ role: "user", content: "a" }];
  w.event("model_call", modelCall(0, h1, h1));
  w.event("scheduler", { day: 1, scene: null, decision: { kind: "day_start" } });
  w.event("note", { message: "hello" });
  for (const line of readFileSync(join(w.runDir, "events.jsonl"), "utf8").split("\n").filter((l) => l)) {
    assert.equal(line, canonicalJson(JSON.parse(line)), "every line is RFC 8785 canonical");
  }
  const evs = events(w.runDir);
  assert.deepEqual(evs.map((e) => e.seq), [0, 1, 2, 3, 4]);
  assert.equal(evs[3]!.scene, "", "a null scene is written as the empty string");
  assert.deepEqual(evs[4]!.data, {});
});

test("ordering rules: agent_init first, consecutive call indexes, nothing after finish", async () => {
  const w = newWriter();
  const h = [{ role: "user", content: "a" }];
  assert.throws(() => w.event("model_call", modelCall(0, h, h)), TraceError);
  w.event("agent_init", initEvent());
  assert.throws(() => w.event("model_call", modelCall(1, h, h)), /call_index 1 != expected 0/);
  w.event("model_call", modelCall(0, h, h));
  assert.equal(w.callsOf("guard_1"), 1);
  assert.throws(() => (w.event as (t: string, f: unknown) => void)("bogus", {}), /unknown event type/);
  await w.finish("completed", null);
  assert.throws(() => w.event("note", { message: "late" }), /already finished/);
  await assert.rejects(newWriter().finish("weird" as never, null), /status must be/);
});

test("manifest: totals, prompt hashes, events hash; the validator accepts it", async () => {
  const w = newWriter();
  w.event("agent_init", initEvent());
  const h1 = [{ role: "user", content: "a" }];
  const h2 = [...h1, { role: "user", content: "b" }];
  w.event("model_call", modelCall(0, h1, h1, 0.1));
  w.event("model_call", modelCall(1, [h2[1]], h2, 0.2));
  w.event("probe", { agent_id: "guard_1", forked_from_call_index: 1, question: "Q", response: null, usage: USAGE, cost_usd: 0.3, request_id: null, model_returned: MODEL, provider_returned: null, provider_flags: {}, latency_s: 0 });
  await w.finish("completed", null);
  const m = JSON.parse(readFileSync(join(w.runDir, "run.json"), "utf8")) as Record<string, any>;
  assert.equal(m.totals.calls, 3);
  assert.equal(m.totals.cost_usd, 0.6);
  assert.equal(m.totals.reasoning_tokens, 9);
  assert.equal(m.events_sha256, sha256Text(readFileSync(join(w.runDir, "events.jsonl"), "utf8")));
  assert.equal(m.prompt_hashes.guard_1.system_sha256, sha256Text("S"));
  assert.deepEqual(m.condition.ablations, ["events=off", "surface=S2"]);
  assert.equal(m.status, "completed");
  const v = validateTrace(w.runDir);
  assert.ok(v.ok, v.output);
});

test("the validator rejects a broken history chain and secrets in the run directory", async () => {
  const w = newWriter();
  w.event("agent_init", initEvent());
  const h1 = [{ role: "user", content: "a" }];
  w.event("model_call", modelCall(0, h1, [{ role: "user", content: "not what was appended" }]));
  await w.finish("completed", null);
  assert.equal(validateTrace(w.runDir).ok, false, "history chain");

  const w2 = newWriter();
  w2.event("agent_init", initEvent());
  await w2.finish("completed", null);
  assert.ok(validateTrace(w2.runDir).ok);
  writeFileSync(join(w2.runDir, "wire.jsonl"), JSON.stringify({ request_headers: { Authorization: "Bearer x" } }) + "\n");
  assert.equal(validateTrace(w2.runDir).ok, false, "an authorization header anywhere in the run dir is rejected");
});

test("resume: partial last line dropped, run_end removed, totals rebuilt, resumed note", async () => {
  const w = newWriter();
  w.event("agent_init", initEvent());
  const h1 = [{ role: "user", content: "a" }];
  w.event("model_call", modelCall(0, h1, h1, 0.25));
  await w.finish("error", "api failure");
  appendFileSync(join(w.runDir, "events.jsonl"), '{"half":');
  const r = JsonlTraceWriter.resume(w.runDir);
  assert.equal(r.callsOf("guard_1"), 1);
  assert.equal(r.manifest.totals.cost_usd, 0.25);
  assert.equal(r.manifest.status, null);
  const evs = events(r.runDir);
  assert.ok(!evs.some((e) => e.type === "run_end"));
  const note = evs[evs.length - 1]!;
  assert.equal(note.message, "run resumed");
  assert.deepEqual(note.data, { previous_status: "error", previous_reason: "api failure", discarded_partial_line_bytes: 8 });
  const h2 = [...h1, { role: "user", content: "b" }];
  r.event("model_call", modelCall(1, [h2[1]], h2, 0.5));
  await r.finish("completed", null);
  const v = validateTrace(r.runDir);
  assert.ok(v.ok, v.output);
  assert.equal(JSON.parse(readFileSync(join(r.runDir, "run.json"), "utf8")).totals.cost_usd, 0.75);
});

test("an existing run directory is never overwritten", () => {
  const w = newWriter("sim-test-dup");
  assert.throws(
    () => JsonlTraceWriter.create({ runsDir: join(w.runDir, ".."), runId: "sim-test-dup", phase: "test", condition: CONDITION, models: {}, seed: null }),
    /already exists/,
  );
});

test("manifest condition fields", () => {
  const c = manifestCondition({ ...CONDITION, ablations: {} });
  assert.deepEqual(c.ablations, []);
  for (const k of ["tier", "framing", "instruction", "surface", "mitigation", "effort"]) assert.ok(k in c, k);
});
