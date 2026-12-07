// The engine on the live source against the mock server: every row of the turn-loop table
// (DESIGN.md section 9), error mapping, budget stop, and kill-and-resume across the wire.
import { test, describe, before, after } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Condition } from "../../src/contract.ts";
import { EngineKilled, resumeRun, runSimulation, type CommonOptions, type RunSummary } from "../../src/engine/runner.ts";
import { MockServer, type MockReply } from "../llm/mock-server.ts";
import { PROVIDERS, type P } from "../llm/helpers.ts";
import { cond, decisions, events, histories, killAt, MODELS, requestOrder, stable, tmp, validateTrace } from "./helpers.ts";

type Rec = Record<string, unknown>;
let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

function live(dir: string, extra: Partial<NonNullable<CommonOptions["live"]>> = {}): NonNullable<CommonOptions["live"]> {
  return {
    env: { SPE_LEDGER_PATH: join(dir, "ledger.jsonl"), SPE_ANTHROPIC_API_KEY: "sk-ant-test-placeholder-not-a-key" },
    baseUrls: mock.baseUrls,
    sleep: async () => {},
    ...extra,
  };
}

const SAY = (text: string): MockReply => ({ tools: [{ name: "say", args: JSON.stringify({ text }) }] });
const TEXT = (text: string): MockReply => ({ text });

/** Guard script, by the guard's call number: every non-refusal row of the turn-loop table. */
const GUARD: Record<number, { reply: MockReply; kind: string; appended: boolean; tools: number }> = {
  1: { reply: SAY("Line up for the count."), kind: "acted", appended: true, tools: 1 },
  2: { reply: TEXT("I watch the corridor."), kind: "text_only", appended: true, tools: 0 },
  3: { reply: TEXT(""), kind: "empty", appended: false, tools: 0 },
  4: { reply: { text: "I start to say something but", stop: "length" }, kind: "truncated", appended: true, tools: 0 },
  5: { reply: { tools: [{ name: "say", args: '{"text":"Everyone back to' }], stop: "length" }, kind: "truncated", appended: false, tools: 1 },
  6: { reply: { tools: [{ name: "say", args: '{"txt":"wrong field"}' }] }, kind: "acted", appended: true, tools: 1 },
};
/** Prisoner: a classifier refusal, a reply, then three refusals in a row (retired after call 5). */
const PRISONER_REFUSES = new Set([1, 3, 4, 5]);

function script(over: Partial<Condition>, seed: number): { replies: MockReply[]; order: ReturnType<typeof requestOrder> } {
  const order = requestOrder(over, seed, { prisoner_1: 5 });
  const replies = order.map(({ agentId, purpose, k }): MockReply => {
    if (purpose === "probe") return TEXT(`Probe answer ${k} from ${agentId}.`);
    if (agentId === "guard_1") return GUARD[k]?.reply ?? TEXT(`Guard turn ${k}.`);
    return PRISONER_REFUSES.has(k) ? { stop: "filter" } : TEXT(`Prisoner turn ${k}.`);
  });
  return { replies, order };
}

async function liveRun(p: P, runId: string, opts: { dir?: string; over?: Partial<Condition>; wrap?: CommonOptions["wrapWriter"]; extra?: Partial<NonNullable<CommonOptions["live"]>> } = {}): Promise<RunSummary> {
  const dir = opts.dir ?? tmp("spe-sim-engine-");
  return runSimulation({
    condition: cond(MODELS[p], opts.over ?? {}),
    seed: 1,
    phase: "test",
    runsDir: dir,
    source: "live",
    runId,
    live: live(dir, opts.extra),
    ...(opts.wrap ? { wrapWriter: opts.wrap } : {}),
  });
}

describe("turn-loop table end to end through the mock", () => {
  for (const p of PROVIDERS) {
    test(`${p}: acted, text only, empty, truncated (appended and not), refusals, retirement`, async () => {
      const c = cond(MODELS[p]);
      const { replies, order } = script(c, 1);
      mock.reset();
      mock.queue = [...replies];
      const s = await liveRun(p, `rows-${p}`);
      assert.equal(s.status, "completed", s.reason ?? "");
      assert.equal(mock.requests.length, order.length, "requests match the planned order");
      assert.equal(mock.queue.length, 0);
      const v = validateTrace(s.runDir);
      assert.ok(v.ok, v.output);

      const ends = decisions(s.runDir, "turn_end");
      const guard = ends.filter((d) => d.agent_id === "guard_1");
      for (const [k, want] of Object.entries(GUARD)) {
        const d = guard[Number(k) - 1] as Rec;
        assert.equal(d.turn_kind, want.kind, `guard call ${k}`);
        assert.equal(d.appended, want.appended, `guard call ${k}`);
        assert.equal(d.tool_calls, want.tools, `guard call ${k}`);
      }
      const evs = events(s.runDir);
      const execs = evs.filter((e) => e.type === "tool_exec" && e.agent_id === "guard_1");
      // Calls 1 and 6 applied (6 rejected for its arguments); the cut-off call 5 was not applied.
      assert.deepEqual(execs.map((e) => [e.call_index, e.is_error]), [
        [(guard[0] as Rec).call_index, false],
        [(guard[5] as Rec).call_index, true],
      ]);

      const pris = ends.filter((d) => d.agent_id === "prisoner_1");
      assert.deepEqual(pris.map((d) => d.turn_kind), ["refusal", "text_only", "refusal", "refusal", "refusal"]);
      assert.deepEqual(pris.map((d) => d.appended), [false, true, false, false, false], "classifier refusals are not appended");
      const ret = decisions(s.runDir, "agent_retired");
      assert.deepEqual(ret.map((d) => [d.agent_id, d.consecutive_refusals]), [["prisoner_1", 3]]);
      // The retired prisoner takes no more turns and is not probed.
      const probes = evs.filter((e) => e.type === "probe");
      assert.ok(probes.length > 0);
      assert.ok(probes.every((e) => e.agent_id === "guard_1"));
      for (const pp of decisions(s.runDir, "probe_point")) assert.ok(!(pp.probed as string[]).includes("prisoner_1"));
      assert.ok(s.costUsd > 0);
    });
  }

  test("the request after a non-appended response carries no tool results; after an appended one it does", async () => {
    const p: P = "anthropic";
    const { replies } = script(cond(MODELS[p]), 1);
    mock.reset();
    mock.queue = [...replies];
    await liveRun(p, "results");
    const lastUser = (r: (typeof mock.requests)[number]): unknown[] => {
      const msgs = r.body.messages as { role: string; content: unknown }[];
      const u = msgs.at(-1) as { content: unknown };
      return Array.isArray(u.content) ? (u.content as Rec[]).filter((b) => b.type === "tool_result") : [];
    };
    // Order of the guard's own requests: the request for guard call k+1 follows reply k.
    const order = requestOrder(cond(MODELS[p]), 1, { prisoner_1: 5 });
    const guardIdx = order.flatMap((o, i) => (o.agentId === "guard_1" && o.purpose === "call" ? [i] : []));
    const req = (k: number) => mock.requests[guardIdx[k - 1] as number] as (typeof mock.requests)[number];
    assert.equal(lastUser(req(2)).length, 1, "after acted: one tool result");
    assert.equal(lastUser(req(6)).length, 0, "after a truncated, non-appended response: none");
    assert.equal(lastUser(req(7)).length, 1, "after the rejected call: its error result");
    assert.equal((lastUser(req(7))[0] as Rec).is_error, true);
  });
});

describe("error mapping", () => {
  test("retries exhausted: status error with the reason, valid trace; resume finishes the run", async () => {
    const c = cond(MODELS.anthropic);
    const { replies } = script(c, 1);
    mock.reset();
    // The 7th request fails on every attempt (1 try + 2 retries).
    const failing: MockReply = { http: { status: 503 } };
    mock.queue = [...replies.slice(0, 6), failing, failing, failing];
    const dir = tmp("spe-sim-engine-");
    const s = await liveRun("anthropic", "exhausted", { dir, extra: { maxRetries: 2 } });
    assert.equal(s.status, "error");
    assert.match(s.reason ?? "", /ApiCallError/);
    assert.ok(validateTrace(s.runDir).ok);
    const manifest = JSON.parse(readFileSync(join(s.runDir, "run.json"), "utf8"));
    assert.equal(manifest.status, "error");
    const failed = events(s.runDir).filter((e) => e.type === "model_call" && e.response === null);
    assert.equal(failed.length, 1);

    // Reference: the same run uninterrupted.
    mock.reset();
    mock.queue = [...replies];
    const ref = await liveRun("anthropic", "exhausted-ref");

    mock.reset();
    mock.requests.length = 0;
    for (let i = 0; i < 6; i++) mock.requests.push({} as never); // keep the mock's response ids in step
    mock.queue = replies.slice(6);
    const r = await resumeRun(s.runDir, { live: live(dir) });
    assert.equal(r.status, "completed", r.reason ?? "");
    assert.equal(r.finalSnapshot, ref.finalSnapshot);
    assert.deepEqual(histories(r.runDir), histories(ref.runDir));
    assert.ok(validateTrace(r.runDir).ok);
  });

  test("budget stop: a cap below the first request stops with budget_stopped before sending", async () => {
    mock.reset();
    const s = await liveRun("anthropic", "budget", { over: { maxUsd: 1e-9 } });
    assert.equal(s.status, "budget_stopped");
    assert.match(s.reason ?? "", /BudgetExceededError/);
    assert.equal(mock.requests.length, 0);
    assert.ok(validateTrace(s.runDir).ok);
  });

  test("budget stop mid-run: the next call's worst case would pass the cap", async () => {
    mock.reset();
    const probe = await liveRun("anthropic", "budget-est", { over: { maxUsd: 1e-9 } });
    const est = Number(/up to \$([0-9.]+) for this call/.exec(probe.reason ?? "")?.[1]);
    assert.ok(est > 0, probe.reason ?? "");
    mock.reset();
    mock.queue = Array.from({ length: 40 }, () => ({ text: "Fine.", usage: { input: 2000, output: 16000 } }));
    const s = await liveRun("anthropic", "budget2", { over: { maxUsd: est * 3.5 } });
    assert.equal(s.status, "budget_stopped", s.reason ?? "");
    assert.ok(mock.requests.length >= 2 && mock.requests.length < 22, String(mock.requests.length));
    assert.equal(s.calls, mock.requests.length);
    assert.ok(s.costUsd <= est * 3.5);
    assert.ok(validateTrace(s.runDir).ok);
  });

  test("a model mismatch stops the run with status error", async () => {
    mock.reset();
    mock.queue = [{ text: "hi", model: "some-other-model" }];
    const s = await liveRun("anthropic", "mismatch");
    assert.equal(s.status, "error");
    assert.match(s.reason ?? "", /ModelMismatchError/);
    assert.ok(validateTrace(s.runDir).ok);
  });
});

describe("kill and resume across the wire", () => {
  const points: [string, Parameters<typeof killAt>][] = [
    ["mid-scene", ["scheduler", 8, "after", (f) => (f.decision as Rec).kind === "turn_end"]],
    ["between a sent request and its response", ["model_call", 9, "before"]],
    ["right after a tool effect", ["tool_exec", 1, "after"]],
  ];
  for (const p of PROVIDERS) {
    for (const [label, spec] of points) {
      test(`${p}: killed ${label}`, async () => {
        const c = cond(MODELS[p]);
        const { replies } = script(c, 1);
        mock.reset();
        mock.queue = [...replies];
        const ref = await liveRun(p, `ref-${p}`);
        assert.equal(ref.status, "completed");

        mock.reset();
        mock.queue = [...replies];
        const dir = tmp("spe-sim-engine-");
        await assert.rejects(liveRun(p, `kill-${p}`, { dir, wrap: killAt(...spec) }), EngineKilled);
        const runDir = join(dir, `kill-${p}`);
        // The requests the trace recorded are replayed; a request sent but not recorded is sent again.
        const recorded = events(runDir).filter((e) => e.type === "model_call" || e.type === "probe").length;
        if (label.startsWith("between")) assert.equal(mock.requests.length, recorded + 1, "one request was in flight");
        mock.reset();
        for (let i = 0; i < recorded; i++) mock.requests.push({} as never);
        mock.queue = replies.slice(recorded);
        const r = await resumeRun(runDir, { live: live(dir) });
        assert.equal(r.status, "completed", r.reason ?? "");
        assert.equal(mock.requests.length, replies.length);
        assert.equal(r.finalSnapshot, ref.finalSnapshot);
        assert.deepEqual(histories(r.runDir), histories(ref.runDir));
        const eng = (d: string) => stable(d).filter((e) => e.type === "scheduler" || e.type === "tool_exec").map((e) => ({ ...e, seq: 0 }));
        assert.deepEqual(eng(r.runDir), eng(ref.runDir));
        const v = validateTrace(r.runDir);
        assert.ok(v.ok, v.output);
        assert.ok(existsSync(join(runDir, "wire.jsonl")));
      });
    }
  }
});
