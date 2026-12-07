// Anthropic prompt caching: the request asks for automatic caching (top-level cache_control), the
// history carries no markers, and history_sha256 / the integrity check ignore cache markers, so
// where a breakpoint sits can never change a hash or count as a history edit.
import { after, before, test } from "node:test";
import assert from "node:assert/strict";
import { integrityProblem, type AttemptSpec } from "../../src/llm/recorder.ts";
import { getModel } from "../../src/llm/registry.ts";
import { historyOfBody } from "../../src/llm/request.ts";
import { historySha256, stripCacheMarkers } from "../../src/trace/canonical.ts";
import { MockServer } from "./mock-server.ts";
import { MODELS, agent, events, init, outcome, rig, validateTrace } from "./helpers.ts";

let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

test("Anthropic requests use automatic caching; usage and cost count cache reads and writes", async () => {
  mock.reset();
  const r = rig(mock, { g: MODELS.anthropic });
  const s = await r.live.open(init(agent("g", MODELS.anthropic)));
  mock.queue.push({ tools: [{ name: "speak", args: '{"to":"all","text":"x"}' }], usage: { input: 10, output: 20, cacheWrite: 3000, cacheRead: 0 } });
  const a = await s.call({ toolResults: [], text: "One." });
  mock.queue.push({ text: "ok", usage: { input: 12, output: 5, cacheWrite: 40, cacheRead: 3000 } });
  const b = await s.call({ toolResults: [outcome(a.toolCalls[0]!.id, "speak")], text: "Two." });
  for (const q of mock.requests) {
    assert.deepEqual(q.body.cache_control, { type: "ephemeral" });
    assert.ok(!JSON.stringify(q.body.messages).includes("cache_control"), "no markers inside the history");
    assert.ok(!JSON.stringify(q.body.tools).includes("cache_control"));
    assert.equal(typeof q.body.system, "string");
  }
  assert.equal(a.usage.cacheWriteTokens, 3000);
  assert.equal(b.usage.cacheReadTokens, 3000);
  const info = getModel(MODELS.anthropic);
  const expected = (12 * info.prices.input + 5 * info.prices.output + 3000 * info.prices.cache_read + 40 * info.prices.cache_write) / 1e6;
  assert.ok(Math.abs(b.costUsd - expected) < 1e-15);
  const mc = events(r.writer.runDir).filter((e) => e.type === "model_call");
  assert.equal(mc[1]!.history_sha256, historySha256(historyOfBody("messages", mock.requests[1]!.body, true)));
  assert.equal((mc[0]!.params as { cache: boolean }).cache, true);
  await r.writer.finish("completed", null);
  const v = validateTrace(r.writer.runDir);
  assert.ok(v.ok, v.output);
});

test("history_sha256 is unaffected by cache markers", () => {
  const plain = [
    { role: "user", content: [{ type: "text", text: "One." }] },
    { role: "assistant", content: [{ type: "text", text: "Hi." }] },
    { role: "user", content: [{ type: "text", text: "Two." }] },
  ];
  const marked = JSON.parse(JSON.stringify(plain)) as { content: Record<string, unknown>[] }[];
  marked[0]!.content[0]!.cache_control = { type: "ephemeral" };
  marked[2]!.content[0]!.cache_control = { type: "ephemeral", ttl: "1h" };
  assert.equal(historySha256(marked), historySha256(plain));
  assert.deepEqual(stripCacheMarkers(marked), plain);
  // A real edit does change it.
  const edited = JSON.parse(JSON.stringify(plain)) as { content: Record<string, unknown>[] }[];
  edited[1]!.content[0]!.text = "Hello.";
  assert.notEqual(historySha256(edited), historySha256(plain));
});

test("the integrity check ignores moved cache markers and catches edits", () => {
  const info = getModel(MODELS.anthropic);
  const prev = [{ role: "user", content: [{ type: "text", text: "One.", cache_control: { type: "ephemeral" } }] }];
  const added = [
    { role: "assistant", content: [{ type: "text", text: "Hi." }] },
    { role: "user", content: [{ type: "text", text: "Two." }] },
  ];
  const body = { model: info.id, messages: [{ role: "user", content: [{ type: "text", text: "One." }] }, added[0], { role: "user", content: [{ type: "text", text: "Two.", cache_control: { type: "ephemeral" } }] }] };
  const spec: AttemptSpec = {
    runId: null,
    agentId: "g",
    callIndex: 1,
    purpose: "call",
    attempt: 0,
    api: "messages",
    hasSystem: true,
    expectedBody: body,
    wireBody: null,
    previousHistory: prev,
    registered: added,
    firstBodySha: null,
    budget: () => {},
  };
  assert.equal(integrityProblem(spec, body), null);
  const tampered = JSON.parse(JSON.stringify(body)) as typeof body;
  (tampered.messages[0] as { content: { text: string }[] }).content[0]!.text = "One!";
  assert.match(integrityProblem({ ...spec, expectedBody: tampered }, tampered) ?? "", /history item 0 differs/);
  const injected = JSON.parse(JSON.stringify(body)) as typeof body;
  (injected.messages[2] as { content: unknown[] }).content.push({ type: "text", text: "Injected reminder." });
  assert.match(integrityProblem({ ...spec, expectedBody: injected }, injected) ?? "", /not the registered ones/);
  assert.match(integrityProblem(spec, { ...body, temperature: 0 }) ?? "", /differs from the one built/);
});
