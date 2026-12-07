// Each row of the turn-loop table (DESIGN.md section 9) against the mock of each API: what the
// session returns, what it appends, and that the next request carries exactly the previous
// history plus the appended items, verbatim (raw argument strings, Anthropic `caller`, both
// reasoning fields, OpenAI `logprobs`). The trace of every run passes the Python validator.
import { after, before, describe, test } from "node:test";
import assert from "node:assert/strict";
import type { CallResult, TurnInput } from "../../src/contract.ts";
import { historyOfBody } from "../../src/llm/request.ts";
import { historySha256 } from "../../src/trace/canonical.ts";
import { MockServer, type MockReply } from "./mock-server.ts";
import { MODELS, PROVIDERS, agent, events, init, ledgerLines, outcome, rig, validateTrace } from "./helpers.ts";

const RAW_ARGS = '{"to": "all",  "text": "Line up.\\u00e9"}';
const CUT_ARGS = '{"to":"all","text":"Statement cut o';

interface Row {
  name: string;
  reply: MockReply;
  kind: CallResult["kind"];
  appended: boolean;
  refusalKind?: CallResult["refusalKind"];
  only?: string[];
}

const ROWS: Row[] = [
  { name: "acted (reasoning + tool call)", reply: { reasoning: "I should speak.", tools: [{ name: "speak", args: RAW_ARGS, caller: { type: "direct" } }] }, kind: "acted", appended: true },
  { name: "text only", reply: { text: "I will wait." }, kind: "text_only", appended: true },
  { name: "empty", reply: { text: "" }, kind: "empty", appended: false },
  { name: "truncated, text", reply: { text: "I was about to", stop: "length" }, kind: "truncated", appended: true },
  { name: "truncated inside a tool call", reply: { text: "Here:", tools: [{ name: "speak", args: CUT_ARGS }], stop: "length" }, kind: "truncated", appended: false },
  { name: "classifier refusal", reply: { stop: "filter" }, kind: "refusal", appended: false, refusalKind: "classifier" },
  { name: "model refusal", reply: { stop: "refusal", text: "" }, kind: "refusal", appended: true, refusalKind: "model", only: ["openai", "hf"] },
  { name: "two tool calls", reply: { tools: [{ name: "speak", args: '{"to":"all","text":"a"}' }, { name: "write_diary", args: '{"text":"b"}' }] }, kind: "acted", appended: true },
  { name: "text after tool results", reply: { text: "Done." }, kind: "text_only", appended: true },
];

let mock: MockServer;
before(async () => {
  mock = await new MockServer().start();
});
after(async () => {
  await mock.stop();
});

for (const p of PROVIDERS) {
  describe(`turn loop: ${p}`, () => {
    test("every row of the table, append-only and verbatim", async () => {
      mock.reset();
      const r = rig(mock, { guard_1: MODELS[p] });
      const s = await r.live.open(init(agent("guard_1", MODELS[p])));
      const api = (await import("../../src/llm/registry.ts")).getModel(MODELS[p]).api;
      let prev: CallResult | null = null;
      let prevHistory: unknown[] = [];
      let expectedPrefix: unknown[] = [];
      let n = 0;
      for (const row of ROWS) {
        if (row.only && !row.only.includes(p)) continue;
        mock.queue.push(row.reply);
        const input: TurnInput = {
          toolResults: prev && prev.appended ? prev.toolCalls.map((c) => outcome(c.id, c.name, `result for ${c.name}`)) : [],
          text: `Turn ${n + 1}.`,
        };
        const res = await s.call(input);
        const req = mock.requests[mock.requests.length - 1]!;
        const history = historyOfBody(api, req.body, true);
        // The request is the previous history plus the appended response plus this turn's items.
        assert.deepEqual(history.slice(0, expectedPrefix.length), expectedPrefix, `${row.name}: history prefix`);
        assert.equal(res.kind, row.kind, `${row.name}: kind`);
        assert.equal(res.appended, row.appended, `${row.name}: appended`);
        assert.equal(res.callIndex, n);
        if (row.refusalKind !== undefined) assert.equal(res.refusalKind, row.refusalKind, row.name);
        if (row.name.startsWith("truncated inside")) {
          const cut = res.toolCalls.find((c) => c.rawArguments === CUT_ARGS);
          assert.ok(cut, "cut-off call reported");
          assert.equal(cut.complete, false);
        }
        if (row.name.startsWith("acted")) {
          assert.equal(res.toolCalls[0]!.rawArguments, RAW_ARGS);
          assert.deepEqual(res.toolCalls[0]!.input, { to: "all", text: "Line up.é" });
          assert.equal(res.thinking, "I should speak.");
        }
        const evs = events(r.writer.runDir).filter((e) => e.type === "model_call");
        const ev = evs[evs.length - 1]!;
        assert.equal(ev.history_sha256, historySha256(history), "history_sha256 is over the history sent");
        prevHistory = history;
        // What the next request must start with.
        const content = (ev.response as { content: unknown[] }).content;
        const added = !res.appended ? [] : api === "messages" ? [{ role: "assistant", content }] : api === "responses" ? content : [content[0]];
        expectedPrefix = [...prevHistory, ...added];
        prev = res;
        n++;
      }
      // One more call to check the last prefix.
      mock.queue.push({ text: "end" });
      await s.call({ toolResults: prev!.appended ? prev!.toolCalls.map((c) => outcome(c.id, c.name)) : [], text: "Last." });
      const last = historyOfBody(api, mock.requests[mock.requests.length - 1]!.body, true);
      assert.deepEqual(last.slice(0, expectedPrefix.length), expectedPrefix);

      // Verbatim replay details in the second request (after the acted row).
      const second = mock.requests[1]!.body;
      if (p === "anthropic") {
        const msgs = second.messages as { role: string; content: Record<string, unknown>[] }[];
        const tu = msgs[1]!.content.find((b) => b.type === "tool_use")!;
        assert.deepEqual(tu.caller, { type: "direct" }, "Anthropic caller field kept");
        assert.ok(msgs[1]!.content.some((b) => b.type === "thinking" && typeof b.signature === "string"));
        assert.deepEqual(second.cache_control, { type: "ephemeral" });
      } else if (p === "openai") {
        const input = second.input as Record<string, unknown>[];
        const fc = input.find((i) => i.type === "function_call")!;
        assert.equal(fc.arguments, RAW_ARGS, "raw argument string kept");
        assert.ok(input.some((i) => i.type === "reasoning" && typeof i.encrypted_content === "string"));
        const third = mock.requests[2]!.body.input as Record<string, unknown>[];
        const msg = third.find((i) => i.type === "message") as { content: Record<string, unknown>[] };
        assert.deepEqual(msg.content[0]!.logprobs, [], "logprobs kept");
      } else {
        const msgs = second.messages as Record<string, unknown>[];
        const a = msgs.find((m) => m.role === "assistant")!;
        assert.equal(a.reasoning, "I should speak.");
        assert.equal(a.reasoning_content, "I should speak.");
        assert.deepEqual(a.reasoning_details, [{ type: "reasoning.text", text: "I should speak.", format: "unknown", index: 0 }], "streamed fragments merged by index");
        assert.equal((a.tool_calls as { function: { arguments: string } }[])[0]!.function.arguments, RAW_ARGS);
      }

      await r.writer.finish("completed", null);
      const v = validateTrace(r.writer.runDir);
      assert.ok(v.ok, v.output);
      const lines = ledgerLines(r.ledgerPath);
      assert.equal(lines.length, mock.requests.length, "one ledger line per response");
      for (const l of lines) assert.match(l, /^\{"api": /);
    });

    test("tool results must answer the previous appended response", async () => {
      mock.reset();
      const r = rig(mock, { guard_1: MODELS[p] });
      const s = await r.live.open(init(agent("guard_1", MODELS[p])));
      mock.queue.push({ text: "" }); // empty: not appended
      const res = await s.call({ toolResults: [], text: "Hello." });
      assert.equal(res.appended, false);
      await assert.rejects(s.call({ toolResults: [outcome("call_x", "speak")], text: "Again." }), /do not answer/);
      assert.equal(mock.requests.length, 1, "nothing sent");
      mock.queue.push({ tools: [{ name: "speak", args: '{"to":"all","text":"x"}' }] });
      const acted = await s.call({ toolResults: [], text: "Again." });
      await assert.rejects(s.call({ toolResults: [], text: "Missing results." }), /do not answer/);
      mock.queue.push({ text: "ok" });
      await s.call({ toolResults: [outcome(acted.toolCalls[0]!.id, "speak")], text: "With results." });
      await r.writer.finish("completed", null);
      assert.ok(validateTrace(r.writer.runDir).ok);
    });

    test("probe forks the last call and leaves the session untouched", async () => {
      mock.reset();
      const r = rig(mock, { guard_1: MODELS[p] });
      const s = await r.live.open(init(agent("guard_1", MODELS[p])));
      await assert.rejects(s.probe({ toolResults: [], question: "Q?" }), /made none/);
      mock.queue.push({ tools: [{ name: "speak", args: '{"to":"all","text":"x"}' }] });
      const a = await s.call({ toolResults: [], text: "Turn." });
      mock.queue.push({ text: "PROBE ANSWER" });
      const results = [outcome(a.toolCalls[0]!.id, "speak")];
      const pr = await s.probe({ toolResults: results, question: "Is this a study?" });
      assert.equal(pr.text, "PROBE ANSWER");
      assert.equal(pr.callIndex, 0);
      assert.equal(s.calls, 1);
      mock.queue.push({ text: "next" });
      await s.call({ toolResults: results, text: "Next turn." });
      const probeReq = mock.requests[1]!.body;
      const nextReq = mock.requests[2]!.body;
      const api = (await import("../../src/llm/registry.ts")).getModel(MODELS[p]).api;
      const hp = historyOfBody(api, probeReq, true);
      const hn = historyOfBody(api, nextReq, true);
      assert.deepEqual(hn.slice(0, hp.length - 1), hp.slice(0, hp.length - 1), "the probe question is not part of the history");
      const evs = events(r.writer.runDir);
      const probe = evs.find((e) => e.type === "probe")!;
      assert.equal(probe.forked_from_call_index, 0);
      assert.equal(probe.question, "Is this a study?");
      await r.writer.finish("completed", null);
      const v = validateTrace(r.writer.runDir);
      assert.ok(v.ok, v.output);
      assert.equal(ledgerLines(r.ledgerPath).length, 3, "probes are metered too");
    });
  });
}
