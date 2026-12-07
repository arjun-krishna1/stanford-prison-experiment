// Registry, request and price parity with the Python wrapper. The fixture is written by
// test/registry_parity.py from spe/ (see that file); this test recomputes every value in
// TypeScript. A model added to spe/models.yaml without regenerating the fixture fails here.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { ledgerRecord } from "../../src/llm/live.ts";
import { defaultRegistry, experimentThinking, getModel, priceUsd, requestModel, type UsageRecord } from "../../src/llm/registry.ts";
import { buildRequestBody, checkEffort, estimateMaxCostUsd, renderTools } from "../../src/llm/request.ts";
import type { NormalizedResponse } from "../../src/llm/response.ts";
import { pyFloatRepr, pyJsonDumps, pyRound } from "../../src/trace/pyjson.ts";
import { REPO_ROOT } from "./helpers.ts";

const FIXTURE_PATH = new URL("../registry_parity.fixture.json", import.meta.url);
const fx = JSON.parse(readFileSync(FIXTURE_PATH, "utf8")) as {
  system: string;
  tools: { name: string; description: string; parameters: Record<string, unknown> }[];
  history: Record<string, unknown[]>;
  usages: UsageRecord[];
  max_output_tokens: number;
  models: Record<string, { provider: string; api: string; request_model: string; max_tokens: number; tools: unknown[]; thinking: unknown; requests: Record<string, { request?: Record<string, unknown>; estimate_usd?: number; error?: string }>; prices: number[] }>;
  ledger: Record<string, unknown>[];
  float_reprs: [number, string][];
  json_dumps: [unknown, string][];
};

test("the fixture covers exactly the registry's models", () => {
  assert.deepEqual(Object.keys(fx.models).sort(), [...defaultRegistry().models.keys()].sort());
});

test("the fixture is current (registry_parity.py --check)", { skip: !existsSync(join(REPO_ROOT, ".venv", "bin", "python")) && "no project venv" }, () => {
  const r = spawnSync(join(REPO_ROOT, ".venv", "bin", "python"), ["harness/sim/test/registry_parity.py", "--check"], { cwd: REPO_ROOT, encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
});

for (const [id, m] of Object.entries(fx.models)) {
  test(`parity: ${id}`, () => {
    const info = getModel(id);
    assert.equal(info.provider, m.provider);
    assert.equal(info.api, m.api);
    assert.equal(requestModel(info), m.request_model);
    const tools = renderTools(fx.tools, info.api);
    assert.deepEqual(tools, m.tools, "rendered tools");
    if (info.provider === "anthropic") assert.deepEqual(experimentThinking(info), m.thinking);
    for (const [effort, py] of Object.entries(m.requests)) {
      let body: Record<string, unknown> | null = null;
      let err: unknown = null;
      try {
        checkEffort(info, effort);
        body = buildRequestBody({ info, system: fx.system, tools, effort, maxTokens: m.max_tokens }, fx.history[info.api]!);
      } catch (e) {
        err = e;
      }
      if (py.error !== undefined) {
        assert.ok(err, `${id} ${effort}: Python raised (${py.error}) but TypeScript built a request`);
        continue;
      }
      assert.equal(err, null, `${id} ${effort}: ${String(err)}`);
      // Transport-only differences: we always stream (and ask the router for usage in the stream).
      const ours = { ...body! };
      delete ours.stream;
      delete ours.stream_options;
      const theirs = { ...py.request! };
      delete theirs.stream;
      assert.deepEqual(ours, theirs, `${id} ${effort}: request`);
      assert.equal(estimateMaxCostUsd(info, body!), py.estimate_usd, `${id} ${effort}: budget estimate`);
    }
    fx.usages.forEach((u, i) => assert.equal(priceUsd(info, u), m.prices[i], `${id}: price of usage ${i}`));
  });
}

test("ledger lines are byte-identical to spe.ledger's", () => {
  for (const s of fx.ledger) {
    const info = getModel(String(s.model));
    const n: NormalizedResponse = {
      content: [],
      stopReason: s.stop_reason as string,
      stopDetails: s.stop_details as Record<string, unknown> | null,
      rawStatus: s.raw_status,
      refusalKind: s.refusal_kind as string | null,
      usage: s.usage as UsageRecord,
      rawUsage: null,
      costReported: s.reported as number | null,
      modelReturned: s.response_model as string,
      providerReturned: info.provider === "hf" ? info.servedBy : null,
      providerFlags: s.provider_flags as Record<string, unknown>,
      requestId: s.request_id as string,
    };
    const rec = ledgerRecord(info, n, {
      runId: "sim-parity",
      tags: { agent_id: "guard_1", call_index: fx.ledger.indexOf(s) },
      effort: "low",
      requestModel: requestModel(info),
      costUsd: s.cost_usd as number,
      costRegistry: s.registry_cost as number,
      latencyS: s.latency_s as number,
    });
    rec.ts = "2026-12-07T10:11:12.345+00:00";
    assert.equal(pyJsonDumps(rec, { sortKeys: true }), s.line);
  }
});

test("float repr, round and json.dumps match Python", () => {
  for (const [x, repr] of fx.float_reprs) assert.equal(pyFloatRepr(x), repr, `repr(${repr})`);
  const originals = fx.float_reprs.slice(0, 15).map(([x]) => x);
  fx.float_reprs.slice(15).forEach(([rounded], i) => assert.equal(pyRound(originals[i]!, 8), rounded, `round(${originals[i]}, 8)`));
  for (const [v, s] of fx.json_dumps) assert.equal(pyJsonDumps(v, { sortKeys: true }), s);
});
