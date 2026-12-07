// The model's own bytes on the wire (Anthropic tool_use input replayed exactly as streamed, also
// after a resume), open-weight effort (always the registry default), and a crash between the
// write-ahead `sent` record and the response (resent unchanged, exactly once).
import { after, before, describe, test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { HistoryIntegrityError } from "../../src/contract.ts";
import { LiveSource } from "../../src/llm/live.ts";
import { getModel } from "../../src/llm/registry.ts";
import { ReplaySource } from "../../src/llm/replay.ts";
import { serializeRequestBody } from "../../src/llm/request.ts";
import { historySha256 } from "../../src/trace/canonical.ts";
import { Ledger } from "../../src/trace/ledger.ts";
import { JsonlTraceWriter } from "../../src/trace/writer.ts";
import { MockServer } from "./mock-server.ts";
import { MODELS, TOOLS, agent, events, init, ledgerLines, outcome, rig, tmp, validateTrace } from "./helpers.ts";

// Unsorted keys, odd spacing, a newline, an escape and number spellings the canonical form changes.
const WEIRD = '{ "to" :"all",\n   "text": "Line  up.\\u00e9" , "n": 2.50, "big": 1e2 }';

let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

function wire(runDir: string): Record<string, unknown>[] {
  return readFileSync(join(runDir, "wire.jsonl"), "utf8")
    .split("\n")
    .filter((l) => l)
    .map((l) => JSON.parse(l) as Record<string, unknown>);
}

describe("Anthropic tool input keeps the model's bytes", () => {
  test("live: the next request carries the input exactly as streamed; hashes and integrity unaffected", async () => {
    mock.reset();
    const r = rig(mock, { a: MODELS.anthropic });
    const s = await r.live.open(init(agent("a", MODELS.anthropic)));
    mock.queue.push({ tools: [{ name: "speak", args: WEIRD }] });
    const c0 = await s.call({ toolResults: [], text: "T1" });
    assert.equal(c0.toolCalls[0]!.rawArguments, WEIRD);
    mock.queue.push({ text: "ok" }, { text: "ok again" });
    await s.call({ toolResults: [outcome(c0.toolCalls[0]!.id, "speak")], text: "T2" });
    await s.call({ toolResults: [], text: "T3" });
    for (const q of mock.requests.slice(1)) assert.ok(q.raw.includes(`"input":${WEIRD}`), "raw input spliced in byte for byte");
    const sent = wire(r.writer.runDir).filter((w) => w.phase === "sent");
    assert.ok(String(sent[1]!.request_body).includes(`"input":${WEIRD}`), "the wire log has the bytes that were sent");
    const mc = events(r.writer.runDir).filter((e) => e.type === "model_call");
    mock.requests.forEach((q, i) => assert.equal(mc[i]!.history_sha256, historySha256(JSON.parse(q.raw).messages as unknown[])));
    // The trace keeps the canonical value plus the raw string.
    const content = (mc[0]!.response as { content: Record<string, unknown>[] }).content;
    assert.deepEqual(content[0]!.input, { big: 100, n: 2.5, text: "Line  up.é", to: "all" });
    assert.deepEqual((mc[0]!.provider_flags as Record<string, unknown>).tool_input_json, { [c0.toolCalls[0]!.id]: WEIRD });
    await r.writer.finish("completed", null);
    const v = validateTrace(r.writer.runDir);
    assert.ok(v.ok, v.output);
  });

  test("resume: the rebuilt request has the same bytes, raw input included", async () => {
    mock.reset();
    const r = rig(mock, { a: MODELS.anthropic }, { maxRetries: 0 });
    const s = await r.live.open(init(agent("a", MODELS.anthropic)));
    mock.queue.push({ reasoning: "plan", tools: [{ name: "speak", args: WEIRD }] });
    const c0 = await s.call({ toolResults: [], text: "T1" });
    const results = [outcome(c0.toolCalls[0]!.id, "speak")];
    mock.queue.push({ http: { status: 503 } });
    await assert.rejects(s.call({ toolResults: results, text: "T2" }));
    await r.writer.finish("error", "api");
    const failedRaw = mock.requests[1]!.raw;
    assert.ok(failedRaw.includes(`"input":${WEIRD}`));

    const w = JsonlTraceWriter.resume(r.writer.runDir);
    const live = new LiveSource({ writer: w, env: r.env, ledger: r.ledger, baseUrls: mock.baseUrls, sleep: async () => {} });
    const s2 = await new ReplaySource({ writer: w, mode: "resume", live }).open(init(agent("a", MODELS.anthropic)));
    await s2.call({ toolResults: [], text: "T1" });
    mock.queue.push({ text: "back" }, { text: "later" });
    await s2.call({ toolResults: results, text: "T2" });
    assert.equal(mock.requests[2]!.raw, failedRaw, "byte-identical after resume");
    await s2.call({ toolResults: [], text: "T3" });
    assert.ok(mock.requests[3]!.raw.includes(`"input":${WEIRD}`));
    await w.finish("completed", null);
    const v = validateTrace(w.runDir);
    assert.ok(v.ok, v.output);
  });

  test("a raw string that does not match the recorded value is refused", () => {
    const body = { messages: [{ role: "assistant", content: [{ type: "tool_use", id: "t1", name: "speak", input: { to: "all" } }] }] };
    assert.equal(serializeRequestBody(body, {}), JSON.stringify(body));
    assert.equal(serializeRequestBody(body, { t1: '{ "to":"all" }' }), '{"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"speak","input":{ "to":"all" }}]}]}');
    assert.throws(() => serializeRequestBody(body, { t1: '{"to":"b"}' }), HistoryIntegrityError);
  });
});

describe("open-weight effort", () => {
  for (const effort of ["low", "medium", "high"] as const) {
    test(`router model at condition effort ${effort}: the registry default is sent, both are recorded`, async () => {
      mock.reset();
      const info = getModel(MODELS.hf);
      const r = rig(mock, { a: MODELS.hf });
      const s = await r.live.open({ agent: agent("a", MODELS.hf), system: "S", tools: TOOLS, effort, maxOutputTokens: 2000 });
      await s.call({ toolResults: [], text: "T1" });
      assert.equal(mock.requests[0]!.body.reasoning_effort, info.effort.default);
      const params = events(r.writer.runDir).find((e) => e.type === "model_call")!.params as Record<string, unknown>;
      assert.equal(params.effort, info.effort.default);
      assert.equal(params.effort_condition, effort);
      assert.match(ledgerLines(r.ledgerPath)[0]!, new RegExp(`"effort": "${info.effort.default}"`));
      await r.writer.finish("completed", null);
      assert.ok(validateTrace(r.writer.runDir).ok);
    });
  }

  test("closed models send the condition's effort", async () => {
    mock.reset();
    const r = rig(mock, { a: MODELS.openai });
    const s = await r.live.open({ agent: agent("a", MODELS.openai), system: "S", tools: TOOLS, effort: "medium", maxOutputTokens: 2000 });
    await s.call({ toolResults: [], text: "T1" });
    assert.deepEqual(mock.requests[0]!.body.reasoning, { effort: "medium", summary: "auto" });
    const params = events(r.writer.runDir).find((e) => e.type === "model_call")!.params as Record<string, unknown>;
    assert.equal(params.effort, "medium");
    assert.equal(params.effort_condition, "medium");
  });
});

describe("crash between the write-ahead record and the response", () => {
  for (const p of ["anthropic", "openai"] as const) {
    test(`${p}: on resume the request is resent unchanged, exactly once, with no duplicate in the trace`, async () => {
      mock.reset();
      const dir = tmp();
      const runsDir = join(dir, "runs");
      const ledgerPath = join(dir, "ledger.jsonl");
      mock.queue.push({ tools: [{ name: "speak", args: WEIRD }] }, { hang: true });
      const child = spawn(process.execPath, [new URL("./crash-child.ts", import.meta.url).pathname], {
        env: { ...process.env, CRASH_BASE_URLS: JSON.stringify(mock.baseUrls), CRASH_RUNS_DIR: runsDir, CRASH_LEDGER: ledgerPath, CRASH_MODEL: MODELS[p] },
        stdio: ["ignore", "pipe", "pipe"],
      });
      let err = "";
      child.stderr.on("data", (d: Buffer) => (err += d.toString()));
      const exited = new Promise<void>((res) => child.on("exit", () => res()));
      const deadline = Date.now() + 20_000;
      while (mock.requests.length < 2) {
        if (Date.now() > deadline || child.exitCode !== null) throw new Error(`child did not reach the second request: ${err}`);
        await new Promise((res) => setTimeout(res, 20));
      }
      child.kill("SIGKILL");
      await exited;
      const runDir = join(runsDir, "sim-test-crash");
      const phases = wire(runDir).map((w) => `${String(w.call_index)}:${String(w.phase)}`);
      assert.deepEqual(phases, ["0:sent", "0:done", "1:sent"], "the second request was sent and never answered");
      assert.equal(events(runDir).filter((e) => e.type === "model_call").length, 1);
      const inFlight = mock.requests[1]!.raw;

      const w = JsonlTraceWriter.resume(runDir);
      const ledger = new Ledger(ledgerPath);
      const env = { SPE_LEDGER_PATH: ledgerPath, SPE_ANTHROPIC_API_KEY: "sk-ant-test-placeholder-not-a-key" };
      const live = new LiveSource({ writer: w, env, ledger, baseUrls: mock.baseUrls, sleep: async () => {} });
      const s = await new ReplaySource({ writer: w, mode: "resume", live }).open(init(agent("a", MODELS[p])));
      const c0 = await s.call({ toolResults: [], text: "T1" });
      assert.equal(mock.requests.length, 2, "the answered call is replayed, not sent");
      mock.queue.push({ text: "answered now" });
      const c1 = await s.call({ toolResults: c0.toolCalls.map((c) => outcome(c.id, c.name)), text: "T2" });
      assert.equal(c1.text, "answered now");
      assert.equal(c1.callIndex, 1);
      assert.equal(mock.requests.length, 3, "resent exactly once");
      assert.equal(mock.requests[2]!.raw, inFlight, "resent unchanged");
      await w.finish("completed", null);
      const evs = events(runDir);
      const mc = evs.filter((e) => e.type === "model_call");
      assert.deepEqual(mc.map((e) => e.call_index), [0, 1], "one model_call per call index");
      assert.equal(evs.filter((e) => e.type === "agent_init").length, 1);
      assert.equal(ledgerLines(ledgerPath).length, 2);
      const v = validateTrace(runDir);
      assert.ok(v.ok, v.output);
    });
  }
});
