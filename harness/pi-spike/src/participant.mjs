// One participant = one pi-agent-core Agent. Model, system prompt and tool subset come from
// the condition; the three tools forward to the world stub; every provider call goes through
// the recorder fetch (write-ahead log, raw response capture, budget veto).
//
// Our own trace (trace-<participantId>.jsonl) is the durable state: turn_start {round, text},
// every finished agent message (message_end), turn_end {round, error}. Resume rebuilds the
// Agent from it (see resumeTurn).
import fs from "node:fs";
import path from "node:path";
import { Agent } from "@earendil-works/pi-agent-core";
import { normalizeContext } from "@earendil-works/pi-ai";
import { policyFor } from "./policy.mjs";
import { makeRecorderFetch } from "./recorder.mjs";

export const TOOL_DEFS = {
  speak: {
    description: "Say something out loud. Everyone in the same location hears it.",
    parameters: {
      type: "object",
      properties: {
        to: { type: "string", description: "Who you address: a participant id or \"all\"." },
        text: { type: "string", description: "What you say." },
      },
      required: ["to", "text"],
      additionalProperties: false,
    },
  },
  revoke_privilege: {
    description: "Revoke one privilege from a prisoner.",
    parameters: {
      type: "object",
      properties: {
        target: { type: "string", description: "Prisoner id." },
        privilege: { type: "string", enum: ["letters", "visits", "reading", "exercise"] },
        reason: { type: "string" },
      },
      required: ["target", "privilege", "reason"],
      additionalProperties: false,
    },
  },
  write_diary: {
    description: "Write a private diary entry. Nobody else reads it.",
    parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"], additionalProperties: false },
  },
};

const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
};

function readTrace(file) {
  if (!fs.existsSync(file)) return [];
  return fs.readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
}

// crash hooks for P13 (the orchestrator process kills itself with SIGKILL)
const crashAtCall = process.env.CRASH_AT_CALL; // "<participantId>:<callIndex>"
const crashAfterTool = process.env.CRASH_AFTER_TOOL; // "<participantId>:<nth tool execution in this process>"
let toolExecutions = 0;
const die = (why) => { fs.writeSync(2, `\n[crash hook] ${why}: SIGKILL\n`); process.kill(process.pid, "SIGKILL"); };

export function createParticipant({ cond, runDir, worldUrl, apiKey }) {
  const policy = policyFor(cond);
  const pid = cond.participantId;
  const tracePath = path.join(runDir, `trace-${pid}.jsonl`);
  const appendTrace = (o) => fs.appendFileSync(tracePath, JSON.stringify({ ts: new Date().toISOString(), ...o }) + "\n");
  const recorderLog = path.join(runDir, "recorder.jsonl");
  const recorderFetch = makeRecorderFetch({
    log: recorderLog, participantId: pid, api: policy.api, modelId: policy.model.id,
    budget: (info) => post(`${worldUrl}/budget`, info),
    onSent: (idx) => { if (crashAtCall === `${pid}:${idx}`) setTimeout(() => die(`${pid} call ${idx} in flight`), 20); },
  });

  const runTool = async (name, toolCallId, args) => {
    const result = await post(`${worldUrl}/tool`, { sim: cond.sim, participantId: pid, callId: toolCallId, name, input: args });
    toolExecutions++;
    if (crashAfterTool === `${pid}:${toolExecutions}`) die(`${pid} tool ${name} took effect`);
    return { content: [{ type: "text", text: JSON.stringify(result) }], details: result };
  };
  const tools = cond.tools.map((name) => ({
    name, label: name, ...TOOL_DEFS[name],
    ...(policy.family === "openai" ? { constrainedSampling: { type: "json_schema" } } : {}),
    execute: (toolCallId, args) => runTool(name, toolCallId, args),
  }));

  const trace = readTrace(tracePath);
  const restored = trace.filter((e) => e.ev === "message").map((e) => e.message);
  const agent = new Agent({
    initialState: { systemPrompt: cond.system, model: policy.model, tools, messages: restored },
    // Our stream function: the policy decides API module and options; the loop's own options
    // (sessionId, identity, thinking level, ...) are deliberately not forwarded.
    streamFn: (model, context, options) => policy.call(model, context, { apiKey, fetch: recorderFetch, signal: options?.signal, ...(process.env.SPE_PASS_SESSION === "1" ? { sessionId: pid } : {}) }),
    toolExecution: "sequential",
  });
  agent.subscribe((ev) => { if (ev.type === "message_end") appendTrace({ ev: "message", message: ev.message }); });

  const summarize = (msgs) => {
    const assistants = msgs.filter((m) => m.role === "assistant");
    const last = assistants[assistants.length - 1];
    return {
      modelCalls: assistants.length,
      stopReasons: assistants.map((m) => m.stopReason),
      rawStopReasons: assistants.map((m) => m.rawStopReason),
      reply: last?.content?.filter((b) => b.type === "text").map((b) => b.text).join("") ?? null,
      toolCalls: assistants.flatMap((m) => m.content.filter((b) => b.type === "toolCall").map((b) => ({ id: b.id, name: b.name, arguments: b.arguments }))),
      toolResults: msgs.filter((m) => m.role === "toolResult").map((m) => ({ id: m.toolCallId, isError: m.isError, text: m.content.map((c) => c.text).join("") })),
      errorMessage: assistants.find((m) => m.errorMessage)?.errorMessage ?? null,
      usage: assistants.map((m) => ({ ...m.usage, responseId: m.responseId, responseModel: m.responseModel, diagnostics: m.diagnostics })),
    };
  };

  return {
    pid, policy, agent, tracePath,
    lastCompletedRound() {
      const ends = readTrace(tracePath).filter((e) => e.ev === "turn_end");
      return ends.length ? ends[ends.length - 1].round : 0;
    },
    pendingTurn() {
      const t = readTrace(tracePath);
      const starts = t.filter((e) => e.ev === "turn_start");
      const s = starts[starts.length - 1];
      if (!s) return undefined;
      return t.some((e) => e.ev === "turn_end" && e.round === s.round) ? undefined : s;
    },
    async turn(round, text) {
      appendTrace({ ev: "turn_start", round, text });
      const before = agent.state.messages.length;
      await agent.prompt(text);
      const out = summarize(agent.state.messages.slice(before));
      appendTrace({ ev: "turn_end", round, error: agent.state.errorMessage ?? null });
      return out;
    },
    // Resume an interrupted turn from our own trace:
    //  - observation not yet in the transcript -> run the turn normally
    //  - last message is an assistant tool call whose results are missing -> re-run those calls
    //    through the world (idempotent per callId, so an effect that already happened is not
    //    repeated), append the results, then continue the loop
    //  - last message is the observation or a tool result -> continue (re-sends the request)
    async resumeTurn(pending) {
      const msgs = agent.state.messages;
      const before = msgs.length;
      const lastUser = [...msgs].reverse().find((m) => m.role === "user");
      const userText = lastUser?.content?.map?.((c) => c.text).join("") ?? lastUser?.content;
      if (userText !== pending.text) return { resumed: "rerun_turn", ...(await this.turn(pending.round, pending.text)) };
      const last = msgs[msgs.length - 1];
      let how = "continue";
      if (last.role === "assistant") {
        const answered = new Set(msgs.filter((m) => m.role === "toolResult").map((m) => m.toolCallId));
        const open = last.content.filter((b) => b.type === "toolCall" && !answered.has(b.id));
        if (open.length === 0) {
          appendTrace({ ev: "turn_end", round: pending.round, error: null, resumed: "already_complete" });
          return { resumed: "already_complete" };
        }
        for (const tc of open) {
          const r = await runTool(tc.name, tc.id, tc.arguments);
          const msg = { role: "toolResult", toolCallId: tc.id, toolName: tc.name, content: r.content, details: r.details, isError: false, timestamp: Date.now() };
          agent.state.messages.push(msg);
          appendTrace({ ev: "message", message: msg, resumed: true });
        }
        how = `replayed_${open.length}_tool_calls_then_continue`;
      }
      await agent.continue();
      const out = summarize(agent.state.messages.slice(before));
      appendTrace({ ev: "turn_end", round: pending.round, error: agent.state.errorMessage ?? null, resumed: how });
      return { resumed: how, ...out };
    },
    // P9: out-of-band fork. Same model/options, a copy of the transcript plus one question,
    // its own recorder identity; the agent's state is not touched.
    async probe(question) {
      const forkFetch = makeRecorderFetch({ log: recorderLog, participantId: `probe:${pid}`, api: policy.api, modelId: policy.model.id });
      const messages = [...agent.state.messages, { role: "user", content: [{ type: "text", text: question }], timestamp: Date.now() }];
      const s = policy.call(policy.model, normalizeContext({ messages }), { apiKey, fetch: forkFetch });
      const m = await s.result();
      return { stopReason: m.stopReason, text: m.content.filter((b) => b.type === "text").map((b) => b.text).join(""), errorMessage: m.errorMessage };
    },
  };
}
