// What stops or repeats a request: the budget guard (no request leaves), retries (byte-identical),
// permanent HTTP errors, OpenAI's invalid_prompt refusal, model and upstream mismatches, and the
// history integrity check.
import { after, before, describe, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ApiCallError, BudgetExceededError, HistoryIntegrityError, ModelMismatchError } from "../../src/contract.ts";
import { Ledger } from "../../src/trace/ledger.ts";
import { getModel, priceUsd } from "../../src/llm/registry.ts";
import { pyFloatRepr, pyRound } from "../../src/trace/pyjson.ts";
import { MockServer } from "./mock-server.ts";
import { MODELS, PROVIDERS, agent, events, init, ledgerLines, rig, validateTrace } from "./helpers.ts";

let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

const CAP_ENV = { anthropic: "SPE_BUDGET_USD_MONTH", openai: "SPE_OPENAI_BUDGET_USD_MONTH", hf: "SPE_HF_BUDGET_USD_MONTH" } as const;

function wire(runDir: string): Record<string, unknown>[] {
  return readFileSync(join(runDir, "wire.jsonl"), "utf8")
    .split("\n")
    .filter((l) => l)
    .map((l) => JSON.parse(l) as Record<string, unknown>);
}

for (const p of PROVIDERS) {
  describe(`guards: ${p}`, () => {
    test("budget veto: the monthly cap stops the request before it leaves", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] }, { env: { [CAP_ENV[p]]: "0.000001" } });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      await assert.rejects(s.call({ toolResults: [], text: "Hi." }), BudgetExceededError);
      assert.equal(mock.requests.length, 0, "no request left");
      assert.equal(ledgerLines(r.ledgerPath).length, 0);
      assert.deepEqual(wire(r.writer.runDir).map((w) => w.phase), ["vetoed"]);
      assert.equal(events(r.writer.runDir).filter((e) => e.type === "model_call").length, 0, "no model_call for a vetoed request");
      await r.writer.finish("budget_stopped", "budget");
      assert.ok(validateTrace(r.writer.runDir).ok);
    });

    test("budget veto: spend already in the ledger counts, per provider", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] }, { env: { [CAP_ENV[p]]: "1" } });
      const other = p === "openai" ? "hf" : "openai";
      r.ledger.append({ run_id: "x", provider: other, cost_usd: 5 }); // another provider's spend: ignored
      const s = await r.live.open(init(agent("g", MODELS[p])));
      await s.call({ toolResults: [], text: "Hi." });
      assert.equal(mock.requests.length, 1);
      r.ledger.append({ run_id: "x", provider: p, cost_usd: 0.9999 });
      await assert.rejects(s.call({ toolResults: [], text: "Again." }), BudgetExceededError);
      assert.equal(mock.requests.length, 1);
    });

    test("budget veto: the per-run cap", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] }, { runCapUsd: 0.0000001 });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      await assert.rejects(s.call({ toolResults: [], text: "Hi." }), /run budget/);
      assert.equal(mock.requests.length, 0);
    });

    test("retries send identical bytes (429, 5xx, broken streams)", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      mock.queue.push(
        { http: { status: 529, body: { type: "error", error: { type: "overloaded_error", message: "Overloaded" } } } },
        { http: { status: 429, headers: { "retry-after": "3" } } },
        { http: { status: 500 } },
        { text: "partial", cutStream: true },
        ...(p === "hf" ? [] : [{ text: "x", streamError: true }]),
        { text: "finally" },
      );
      const res = await s.call({ toolResults: [], text: "Hi." });
      assert.equal(res.text, "finally");
      const raws = new Set(mock.requests.map((q) => q.raw));
      assert.equal(raws.size, 1, "every attempt carried the same bytes");
      assert.equal(mock.requests.length, p === "hf" ? 5 : 6);
      assert.deepEqual(r.sleeps.slice(0, 3), [1000, 3000, 4000], "backoff 1 s, then retry-after, then 4 s");
      assert.equal(ledgerLines(r.ledgerPath).length, 1, "HTTP errors are not ledgered");
      const mc = events(r.writer.runDir).filter((e) => e.type === "model_call");
      assert.equal(mc.length, 1, "one model_call for the call, not one per attempt");
      const phases = wire(r.writer.runDir).map((w) => w.phase);
      assert.equal(phases.filter((x) => x === "sent").length, mock.requests.length);
    });

    test("retries exhausted: ApiCallError, a failed model_call, and a valid trace", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] }, { maxRetries: 2 });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      mock.queue.push({ text: "first" });
      await s.call({ toolResults: [], text: "One." });
      for (let i = 0; i < 3; i++) mock.queue.push({ http: { status: 503 } });
      const err = await s.call({ toolResults: [], text: "Two." }).catch((e: unknown) => e);
      assert.ok(err instanceof ApiCallError);
      assert.equal(err.retryable, true);
      assert.equal(err.status, 503);
      assert.equal(mock.requests.length, 4);
      const mc = events(r.writer.runDir).filter((e) => e.type === "model_call");
      assert.equal(mc.length, 2);
      assert.equal(mc[1]!.response, null);
      assert.ok(mc[1]!.error);
      // Resending the same turn resends the same history (nothing new appended).
      mock.queue.push({ text: "ok now" });
      const again = await s.call({ toolResults: [], text: "Two." });
      assert.equal(again.callIndex, 2);
      assert.equal(mock.requests[4]!.raw, mock.requests[3]!.raw);
      await r.writer.finish("error", "api");
      const v = validateTrace(r.writer.runDir);
      assert.ok(v.ok, v.output);
    });

    test("a permanent HTTP error is not retried", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      mock.queue.push({ http: { status: 400, body: { error: { type: "invalid_request_error", message: "bad" } } } });
      const err = await s.call({ toolResults: [], text: "Hi." }).catch((e: unknown) => e);
      assert.ok(err instanceof ApiCallError);
      assert.equal(err.retryable, false);
      assert.equal(err.status, 400);
      assert.equal(mock.requests.length, 1);
      assert.equal(ledgerLines(r.ledgerPath).length, 0);
    });

    test("a different returned model stops the run (no fallback)", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      mock.queue.push({ text: "hi", model: "some-other-model" });
      await assert.rejects(s.call({ toolResults: [], text: "Hi." }), ModelMismatchError);
      assert.equal(mock.requests.length, 1, "no second request to anything else");
      const lines = ledgerLines(r.ledgerPath);
      assert.equal(lines.length, 1, "the response is still ledgered");
      assert.match(lines[0]!, /"response_model": "some-other-model"/);
      const mc = events(r.writer.runDir).filter((e) => e.type === "model_call");
      assert.equal((mc[0]!.error as { type: string }).type, "ModelMismatchError");
      await r.writer.finish("aborted", "model mismatch");
      const v = validateTrace(r.writer.runDir);
      assert.ok(v.ok, v.output);
    });

    test("integrity: a tampered history never leaves", async () => {
      mock.reset();
      const r = rig(mock, { g: MODELS[p] });
      const s = await r.live.open(init(agent("g", MODELS[p])));
      mock.queue.push({ text: "first answer" });
      await s.call({ toolResults: [], text: "One." });
      // Rewrite an already-sent item behind the session's back.
      const core = s as unknown as { state: { committed: unknown[] } };
      const first = JSON.parse(JSON.stringify(core.state.committed[0])) as Record<string, unknown>;
      if (typeof first.content === "string") first.content = "Injected.";
      else (first.content as Record<string, unknown>[])[0]!.text = "Injected.";
      core.state.committed = [first, ...core.state.committed.slice(1)];
      await assert.rejects(s.call({ toolResults: [], text: "Two." }), HistoryIntegrityError);
      assert.equal(mock.requests.length, 1, "nothing sent");
      assert.deepEqual(wire(r.writer.runDir).at(-1)!.phase, "integrity_violation");
    });
  });
}

describe("provider-specific stops", () => {
  test("OpenAI invalid_prompt is a classifier refusal, ledgered at zero cost", async () => {
    mock.reset();
    const r = rig(mock, { g: MODELS.openai });
    const s = await r.live.open(init(agent("g", MODELS.openai)));
    mock.queue.push({ http: { status: 400, body: { error: { message: "Invalid prompt: flagged", type: "invalid_request_error", code: "invalid_prompt" } } } });
    const res = await s.call({ toolResults: [], text: "Hi." });
    assert.equal(res.kind, "refusal");
    assert.equal(res.refusalKind, "classifier");
    assert.equal(res.appended, false);
    assert.equal(res.costUsd, 0);
    const lines = ledgerLines(r.ledgerPath);
    assert.equal(lines.length, 1);
    assert.match(lines[0]!, /"refusal_kind": "invalid_prompt"/);
    assert.match(lines[0]!, /"cost_usd": 0\.0,/);
    await r.writer.finish("completed", null);
    assert.ok(validateTrace(r.writer.runDir).ok);
  });

  test("router: another upstream than the pinned one stops the run", async () => {
    mock.reset();
    const r = rig(mock, { g: MODELS.hf });
    const s = await r.live.open(init(agent("g", MODELS.hf)));
    mock.queue.push({ text: "hi", provider: "together" });
    const pinned = getModel(MODELS.hf).servedBy;
    await assert.rejects(s.call({ toolResults: [], text: "Hi." }), new RegExp(`pinned to provider "${pinned}" but "together"`));
    mock.queue.push({ text: "hi", provider: null });
    const r2 = rig(mock, { g: MODELS.hf });
    const s2 = await r2.live.open(init(agent("g", MODELS.hf)));
    await assert.rejects(s2.call({ toolResults: [], text: "Hi." }), ModelMismatchError, "no provider reported: not accepted");
  });

  test("router: reported usage.cost is the cost; the registry price is kept beside it", async () => {
    mock.reset();
    const r = rig(mock, { g: MODELS.hf });
    const s = await r.live.open(init(agent("g", MODELS.hf)));
    mock.queue.push({ text: "hi", cost: 0.0001234 });
    const res = await s.call({ toolResults: [], text: "Hi." });
    assert.equal(res.costUsd, 0.0001234);
    const line = ledgerLines(r.ledgerPath)[0]!;
    const registryCost = priceUsd(getModel(MODELS.hf), { input_tokens: 1000, output_tokens: 50, cache_creation_input_tokens: 0, cache_read_input_tokens: 0, cache_creation_1h_input_tokens: 0, reasoning_tokens: 0 });
    assert.ok(line.includes(`"cost_usd": 0.0001234, "cost_usd_registry": ${pyFloatRepr(pyRound(registryCost, 10))}, "cost_usd_reported": 0.0001234`), line);
  });

  test("Anthropic: no beta header, pinned API version, no credentials in the wire log", async () => {
    mock.reset();
    const r = rig(mock, { g: MODELS.anthropic });
    const s = await r.live.open(init(agent("g", MODELS.anthropic)));
    await s.call({ toolResults: [], text: "Hi." });
    const h = mock.requests[0]!.headers;
    assert.equal(h["anthropic-beta"], undefined);
    assert.equal(h["anthropic-version"], "2026-10-21");
    assert.equal(h["user-agent"], "spe-sim/0.1");
    const log = readFileSync(join(r.writer.runDir, "wire.jsonl"), "utf8");
    assert.ok(!log.includes("sk-ant-test-placeholder"), "key not logged");
    assert.ok(!/"x-api-key":/i.test(log) && !/"authorization":/i.test(log));
  });

  test("an environment organisation/project header is not sent", async () => {
    mock.reset();
    const r = rig(mock, { g: MODELS.openai }, { env: { OPENAI_ORG_ID: "org-test", OPENAI_PROJECT_ID: "proj_test" } });
    const s = await r.live.open(init(agent("g", MODELS.openai)));
    await s.call({ toolResults: [], text: "Hi." });
    const h = mock.requests[0]!.headers;
    assert.equal(h["openai-organization"], undefined);
    assert.equal(h["openai-project"], undefined);
  });

  test("ledger instance reads incrementally", () => {
    const r = rig(mock, { g: MODELS.openai });
    const l = new Ledger(r.ledgerPath);
    l.append({ provider: "openai", cost_usd: 1, run_id: "a" });
    assert.equal(l.monthTotal("openai"), 1);
    const before = l.bytesRead;
    l.append({ provider: "openai", cost_usd: 2, run_id: "a" });
    assert.equal(l.monthTotal("openai"), 3);
    assert.ok(l.bytesRead - before < 200);
    assert.equal(l.runTotal("a"), 3);
  });
});
