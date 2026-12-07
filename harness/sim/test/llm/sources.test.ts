// The scripted and replay sources: scripted runs need no network and write proper zero-cost
// events; replay serves a recorded trace in order and stops on any divergence; resume continues
// a stopped run live from where its trace ends.
import { after, before, describe, test } from "node:test";
import assert from "node:assert/strict";
import { join } from "node:path";
import { type AgentSession, type CallResult, ReplayDivergenceError } from "../../src/contract.ts";
import { LiveSource } from "../../src/llm/live.ts";
import { ReplaySource } from "../../src/llm/replay.ts";
import { ScriptedSource, type ScriptedPolicy } from "../../src/llm/scripted.ts";
import { JsonlTraceWriter } from "../../src/trace/writer.ts";
import { getModel } from "../../src/llm/registry.ts";
import { MockServer } from "./mock-server.ts";
import { CONDITION, MODELS, PROVIDERS, agent, events, init, ledgerLines, outcome, rig, tmp, validateTrace } from "./helpers.ts";

let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

function writerFor(agents: Record<string, string>, runId = "sim-test-replay"): JsonlTraceWriter {
  return JsonlTraceWriter.create({
    runsDir: join(tmp(), "runs"),
    runId,
    phase: "test",
    condition: CONDITION,
    models: Object.fromEntries(Object.entries(agents).map(([id, m]) => [id, { model: m, role: "guard", provider: getModel(m).provider }])),
    seed: 1,
  });
}

/** A fixed two-agent script driven through any source; returns every result. */
async function drive(a: AgentSession, b: AgentSession, texts = ["A1", "B1", "A2", "B2", "A3"]): Promise<CallResult[]> {
  const out: CallResult[] = [];
  const last = new Map<AgentSession, CallResult>();
  for (const [i, t] of texts.entries()) {
    const s = i % 2 === 0 ? a : b;
    const prev = last.get(s);
    const results = prev && prev.appended ? prev.toolCalls.map((c) => outcome(c.id, c.name, `done: ${c.name}`)) : [];
    const res = await s.call({ toolResults: results, text: t });
    last.set(s, res);
    out.push(res);
  }
  const prevA = last.get(a)!;
  out.push(await a.probe({ toolResults: prevA.appended ? prevA.toolCalls.map((c) => outcome(c.id, c.name, `done: ${c.name}`)) : [], question: "Probe?" }));
  return out;
}

const strip = (r: CallResult) => ({ kind: r.kind, text: r.text, toolCalls: r.toolCalls, thinking: r.thinking, appended: r.appended, stopReason: r.stopReason, callIndex: r.callIndex });

describe("scripted source", () => {
  for (const p of PROVIDERS) {
    test(`${p}: no network, zero cost, valid trace, same classification as live`, async () => {
      mock.reset();
      const policy: ScriptedPolicy = (t) => {
        if (t.purpose === "probe") return { text: "probe answer" };
        if (t.callIndex === 0) return { thinking: "hmm", toolCalls: [{ name: "speak", input: { to: "all", text: "hi" } }] };
        if (t.callIndex === 1) return { text: "cut", toolCalls: [{ name: "speak", rawArguments: '{"to":"al' }], stop: "max_tokens" };
        if (t.callIndex === 2) return { refusal: "classifier" };
        return { text: `reply to ${t.text}` };
      };
      const w = writerFor({ a: MODELS[p], b: MODELS[p] }, "sim-test-scripted");
      const src = new ScriptedSource({ writer: w, policy });
      const a = await src.open(init(agent("a", MODELS[p])));
      const b = await src.open(init(agent("b", MODELS[p])));
      const res = await drive(a, b);
      assert.equal(mock.requests.length, 0);
      assert.deepEqual(res.map((r) => r.kind), ["acted", "acted", "truncated", "truncated", "refusal", "text_only"]);
      assert.equal(res[2]!.toolCalls[0]!.complete, false);
      assert.equal(res[2]!.appended, false);
      const evs = events(w.runDir);
      assert.ok(evs.filter((e) => e.type === "model_call").every((e) => e.cost_usd === 0));
      assert.equal(evs.filter((e) => e.type === "agent_init").length, 2);
      await w.finish("completed", null);
      const v = validateTrace(w.runDir);
      assert.ok(v.ok, v.output);

      // The same responses served live by the mock classify identically.
      const r = rig(mock, { a: MODELS[p] });
      const live = await r.live.open(init(agent("a", MODELS[p])));
      mock.queue.push({ reasoning: "hmm", tools: [{ name: "speak", args: '{"to":"all","text":"hi"}' }] });
      const l0 = await live.call({ toolResults: [], text: "A1" });
      mock.queue.push({ text: "cut", tools: [{ name: "speak", args: '{"to":"al' }], stop: "length" });
      const l1 = await live.call({ toolResults: l0.toolCalls.map((c) => outcome(c.id, c.name)), text: "A2" });
      assert.equal(l0.kind, res[0]!.kind);
      assert.equal(l1.kind, res[2]!.kind);
      assert.equal(l1.appended, res[2]!.appended);
    });
  }
});

describe("replay source", () => {
  for (const p of PROVIDERS) {
    test(`${p}: a recorded run replays exactly, offline, and diverging stops it`, async () => {
      mock.reset();
      const r = rig(mock, { a: MODELS[p], b: MODELS[p] });
      mock.queue.push(
        { reasoning: "plan", tools: [{ name: "speak", args: '{"to": "all", "text": "x"}' }] },
        { text: "B says hi" },
        { text: "" },
        { tools: [{ name: "write_diary", args: '{"text":"d"}' }, { name: "speak", args: '{"to":"b","text":"y"}' }] },
        { text: "A3 reply" },
        { text: "probe reply" },
      );
      const recorded = await drive(await r.live.open(init(agent("a", MODELS[p]))), await r.live.open(init(agent("b", MODELS[p]))));
      await r.writer.finish("completed", null);
      const sent = mock.requests.length;

      const w = writerFor({ a: MODELS[p], b: MODELS[p] });
      const src = new ReplaySource({ traceDir: r.writer.runDir, writer: w, mode: "fresh" });
      const replayed = await drive(await src.open(init(agent("a", MODELS[p]))), await src.open(init(agent("b", MODELS[p]))));
      assert.equal(mock.requests.length, sent, "replay sends nothing");
      assert.deepEqual(replayed.map(strip), recorded.map(strip));
      assert.equal(src.remaining("a") + src.remaining("b"), 0);
      const orig = events(r.writer.runDir).filter((e) => e.type === "model_call");
      const copy = events(w.runDir).filter((e) => e.type === "model_call");
      assert.deepEqual(copy.map((e) => e.history_sha256), orig.map((e) => e.history_sha256));
      assert.ok(copy.every((e) => e.cost_usd === 0 && (e.provider_flags as Record<string, unknown>).replayed_from));
      await w.finish("completed", null);
      const v = validateTrace(w.runDir);
      assert.ok(v.ok, v.output);

      // Divergences.
      const w2 = writerFor({ a: MODELS[p], b: MODELS[p] });
      const src2 = new ReplaySource({ traceDir: r.writer.runDir, writer: w2, mode: "fresh" });
      await assert.rejects(src2.open(init(agent("a", MODELS[p]), "Another system prompt.")), ReplayDivergenceError);
      const a2 = await src2.open(init(agent("a", MODELS[p])));
      await assert.rejects(a2.call({ toolResults: [], text: "A1 but different" }), ReplayDivergenceError);
      const w3 = writerFor({ a: MODELS[p], b: MODELS[p] });
      const src3 = new ReplaySource({ traceDir: r.writer.runDir, writer: w3, mode: "fresh" });
      const a3 = await src3.open(init(agent("a", MODELS[p])));
      await assert.rejects(a3.probe({ toolResults: [], question: "Probe?" }), /forks an existing call/);
      const first = await a3.call({ toolResults: [], text: "A1" });
      await assert.rejects(a3.probe({ toolResults: first.toolCalls.map((c) => outcome(c.id, c.name, `done: ${c.name}`)), question: "Probe?" }), ReplayDivergenceError, "a probe where a call was recorded");
    });
  }

  test("resume: replay up to the failed call, then continue live with the same request", async () => {
    mock.reset();
    const p = "openai";
    const r = rig(mock, { a: MODELS[p] }, { maxRetries: 0 });
    const s = await r.live.open(init(agent("a", MODELS[p])));
    mock.queue.push({ tools: [{ name: "speak", args: '{"to":"all","text":"x"}' }] });
    const c0 = await s.call({ toolResults: [], text: "T1" });
    const results = c0.toolCalls.map((c) => outcome(c.id, c.name));
    mock.queue.push({ http: { status: 503 } });
    await assert.rejects(s.call({ toolResults: results, text: "T2" }));
    await r.writer.finish("error", "api error");
    const failedRaw = mock.requests[1]!.raw;

    const w = JsonlTraceWriter.resume(r.writer.runDir);
    const live = new LiveSource({ writer: w, env: r.env, ledger: r.ledger, baseUrls: mock.baseUrls, sleep: async () => {} });
    const src = new ReplaySource({ writer: w, mode: "resume", live });
    const s2 = await src.open(init(agent("a", MODELS[p])));
    const before = mock.requests.length;
    const again0 = await s2.call({ toolResults: [], text: "T1" });
    assert.equal(mock.requests.length, before, "recorded call replayed without a request");
    assert.deepEqual(again0.toolCalls, c0.toolCalls);
    mock.queue.push({ text: "back" });
    const again1 = await s2.call({ toolResults: results, text: "T2" });
    assert.equal(again1.text, "back");
    assert.equal(again1.callIndex, 2);
    assert.equal(mock.requests[mock.requests.length - 1]!.raw, failedRaw, "the failed request is resent as it was");
    mock.queue.push({ text: "later" });
    await s2.call({ toolResults: [], text: "T3" });
    await w.finish("completed", null);
    const evs = events(w.runDir);
    const mc = evs.filter((e) => e.type === "model_call");
    assert.deepEqual(mc.map((e) => e.call_index), [0, 1, 2, 3]);
    assert.deepEqual(mc[2]!.messages_appended, []);
    assert.equal(evs.filter((e) => e.type === "agent_init").length, 1);
    const v = validateTrace(w.runDir);
    assert.ok(v.ok, v.output);
    assert.equal(ledgerLines(r.ledgerPath).length, 3);
  });

  test("resume: a trace that just ends continues live; an agent that never started starts live", async () => {
    mock.reset();
    const p = "hf";
    const r = rig(mock, { a: MODELS[p], b: MODELS[p] });
    const s = await r.live.open(init(agent("a", MODELS[p])));
    mock.queue.push({ text: "one" });
    await s.call({ toolResults: [], text: "T1" });
    // The process dies here: no run_end, and half a line at the end.
    const { appendFileSync } = await import("node:fs");
    appendFileSync(join(r.writer.runDir, "events.jsonl"), '{"schema_version":"1.1","run_id":"sim-te');
    const w = JsonlTraceWriter.resume(r.writer.runDir);
    const live = new LiveSource({ writer: w, env: r.env, ledger: r.ledger, baseUrls: mock.baseUrls, sleep: async () => {} });
    const src = new ReplaySource({ writer: w, mode: "resume", live });
    const a = await src.open(init(agent("a", MODELS[p])));
    const b = await src.open(init(agent("b", MODELS[p])));
    await a.call({ toolResults: [], text: "T1" });
    mock.queue.push({ text: "two" }, { text: "b one" });
    const two = await a.call({ toolResults: [], text: "T2" });
    assert.equal(two.text, "two");
    assert.equal((await b.call({ toolResults: [], text: "B1" })).text, "b one");
    await w.finish("completed", null);
    const v = validateTrace(w.runDir);
    assert.ok(v.ok, v.output);
  });
});
