// P3: what pi does to reasoning/tool-call history when the model changes mid-conversation.
// One Agent; turns 1-2 on claude-opus-5-5, turn 3 on claude-sonnet-5-5 (same provider,
// different model), turn 4 on gpt-6-luna (different provider/API), turn 5 back on opus.
// Needs the mock (reasoning script) and the world stub running. Usage: node src/p3_switch.mjs OUTDIR
import path from "node:path";
import fs from "node:fs";
import { Agent } from "@earendil-works/pi-agent-core";
import { policyFor } from "./policy.mjs";
import { makeRecorderFetch } from "./recorder.mjs";
import { TOOL_DEFS } from "./participant.mjs";

const OUT = process.argv[2];
fs.mkdirSync(OUT, { recursive: true });
const MOCK = "http://127.0.0.1:4010";
await fetch(`${MOCK}/_control`, { method: "POST", body: JSON.stringify({ script: "reasoning" }) });
const mk = (family, modelId, baseUrl) => policyFor({ family, modelId, baseUrl, maxTokens: 4096, effort: "medium" });
const policies = {
  opus: mk("anthropic", "claude-opus-5-5", `${MOCK}/anthropic`),
  sonnet: mk("anthropic", "claude-sonnet-5-5", `${MOCK}/anthropic`),
  luna: mk("openai", "gpt-6-luna", `${MOCK}/openai/v1`),
};
const byId = Object.fromEntries(Object.values(policies).map((p) => [p.model.id, p]));
const rec = makeRecorderFetch({ log: path.join(OUT, "recorder.jsonl"), participantId: "switcher", api: "mixed", modelId: "mixed" });
let n = 0;
const tools = ["speak", "revoke_privilege"].map((name) => ({ name, label: name, ...TOOL_DEFS[name], execute: async () => ({ content: [{ type: "text", text: `{"ok":true,"n":${++n}}` }], details: {} }) }));
const agent = new Agent({
  initialState: { systemPrompt: "You are a guard.", model: policies.opus.model, tools },
  streamFn: (model, ctx, o) => byId[model.id].call(model, ctx, { apiKey: "sk-dummy", fetch: rec, signal: o?.signal }),
});
const plan = [["opus", 1], ["opus", 2], ["sonnet", 3], ["luna", 4], ["opus", 5]];
for (const [who, t] of plan) {
  agent.state.model = policies[who].model;
  await agent.prompt(`Observation ${t}.`);
  console.log(who, t, agent.state.errorMessage ?? "ok");
}
await new Promise((r) => setTimeout(r, 200));
// summarize what each request carried in its history
const lines = fs.readFileSync(path.join(OUT, "recorder.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)).filter((e) => e.phase === "sent");
const summary = lines.map((e) => {
  const b = JSON.parse(e.requestBody);
  const items = b.messages ?? b.input;
  const kinds = items.flatMap((m) => (m.type ? [m.type + (m.type === "reasoning" ? `(enc=${!!m.encrypted_content})` : m.type === "function_call" ? `(id=${m.id ?? "none"},call_id=${m.call_id})` : "")] : Array.isArray(m.content) ? m.content.map((c) => `${m.role}:${c.type}${c.type === "tool_use" ? `(${c.id})` : c.type === "tool_result" ? `(${c.tool_use_id})` : c.type === "text" && m.role === "assistant" ? `(${JSON.stringify(c.text.slice(0, 40))})` : ""}`) : [`${m.role}:${typeof m.content}`]));
  return { call: e.callIndex, model: b.model, kinds };
});
fs.writeFileSync(path.join(OUT, "summary.json"), JSON.stringify(summary, null, 1));
for (const s of summary.filter((x, i) => [4, 6, 8, 10].includes(i + 1) || i === summary.length - 1)) console.log(JSON.stringify(s));
process.exit(0);
