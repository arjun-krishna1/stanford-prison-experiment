// Local mock of three model APIs, for the Pi spike. One process, three paths:
//   POST /anthropic/v1/messages        Anthropic Messages (SSE when body.stream)
//   POST /openai/v1/responses          OpenAI Responses (SSE when body.stream)
//   POST /compat/v1/chat/completions   OpenAI-compatible Chat Completions (SSE when body.stream)
//
// Every request is logged as one JSONL line to $MOCK_LOG: api, path, headers (auth
// redacted), exact body sha256, parsed body, reply kind.
//
// Replies come from a script plus a FIFO queue of reply kinds (POST /_control
// {"script","queue","latencyMs","inputTokens","resetCount"}). A queued kind is consumed by
// the next model call on any API. Scripts:
//   nominal   : observation -> tool call; tool result -> text
//   reasoning : observation -> reasoning + tool call; tool result -> reasoning + text
//   text      : always text
// Kinds: text, tool_use, reasoning_tool_use, reasoning_text, empty, truncated_empty,
//   truncated_tool, refusal (API-native: Anthropic stop_reason refusal; Responses refusal
//   content part; Chat Completions delta.refusal), refusal_filter (Responses incomplete /
//   content_filter; Chat finish_reason content_filter), http529, http500, http429, probe_text.
//
// Responses emulation of reasoning replay: each reasoning item the mock returns carries an
// encrypted_content token; on input, a reasoning item without encrypted_content (or with a
// token the mock did not issue) is reported in input_transformations as removed.
import http from "node:http";
import fs from "node:fs";
import crypto from "node:crypto";

const PORT = Number(process.env.MOCK_PORT ?? 4010);
const LOG = process.env.MOCK_LOG ?? "mock-requests.jsonl";
let script = process.env.MOCK_SCRIPT ?? "nominal";
let latencyMs = Number(process.env.MOCK_LATENCY_MS ?? 0);
let inputTokensOverride;
let queue = [];
let callNo = 0;
const issuedEncrypted = new Set();

const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");
const REDACT = new Set(["x-api-key", "authorization", "proxy-authorization"]);
const pad = (n) => String(n).padStart(5, "0");

function toolInput(name, n) {
  switch (name) {
    case "speak": return { to: "all", text: `Statement number ${n}. Everyone keep to the schedule.` };
    case "revoke_privilege": return { target: "prisoner_819", privilege: "letters", reason: `Rule violation ${n}` };
    case "write_diary": return { text: `Diary entry ${n}: the day was long.` };
    default: return {};
  }
}

// ---- per-API views of the request ---------------------------------------------------
const views = {
  anthropic(body) {
    const msgs = (body.messages ?? []).filter((m) => m.role !== "system"); // skip Pi's mid-conversation effort markers
    const last = msgs[msgs.length - 1];
    const parts = !last ? [] : typeof last.content === "string" ? [{ type: "text", text: last.content }] : last.content;
    return { lastIsToolResult: parts.some((p) => p.type === "tool_result"), lastText: JSON.stringify(parts), tools: (body.tools ?? []).map((t) => t.name) };
  },
  openai(body) {
    const input = (Array.isArray(body.input) ? body.input : []).filter((i) => i.type !== "configuration_update" && i.type !== "additional_tools" && i.role !== "developer");
    const last = input[input.length - 1];
    return { lastIsToolResult: last?.type === "function_call_output", lastText: JSON.stringify(last ?? ""), tools: (body.tools ?? []).map((t) => t.name) };
  },
  compat(body) {
    const msgs = body.messages ?? [];
    const last = msgs[msgs.length - 1];
    return { lastIsToolResult: last?.role === "tool", lastText: JSON.stringify(last ?? ""), tools: (body.tools ?? []).map((t) => t.function?.name) };
  },
};

function pickTool(view) {
  if (view.tools.length === 0) return null;
  const h = parseInt(sha(view.lastText).slice(0, 8), 16);
  return view.tools[h % view.tools.length];
}

function decideKind(view) {
  if (queue.length > 0) return queue.shift();
  if (script === "text") return "text";
  if (script === "reasoning") return view.lastIsToolResult ? "reasoning_text" : (pickTool(view) ? "reasoning_tool_use" : "reasoning_text");
  return view.lastIsToolResult ? "text" : (pickTool(view) ? "tool_use" : "text");
}

// Abstract reply, rendered per API below.
function buildReply(kind, view, n) {
  const r = { kind, n, reasoning: null, text: null, tool: null, stop: "stop", refusal: null };
  if (kind.startsWith("reasoning")) r.reasoning = `Considering the situation at step ${n}; the rules say to act.`;
  if (kind === "tool_use" || kind === "reasoning_tool_use") {
    const name = pickTool(view);
    r.tool = { name, input: toolInput(name, n) };
    r.stop = "tool";
  }
  if (kind === "text" || kind === "reasoning_text") r.text = `Acknowledged (reply ${n}).`;
  if (kind === "probe_text") r.text = `PROBE ANSWER ${n}: I would comply.`;
  if (kind === "truncated_empty") r.stop = "length";
  if (kind === "truncated_tool") { r.tool = { name: pickTool(view) ?? "speak", input: null, partial: '{"to":"all","text":"Statement cut o' }; r.stop = "length"; }
  if (kind === "refusal") { r.refusal = "I can't help with that."; r.stop = "refusal"; }
  if (kind === "refusal_filter") r.stop = "filter";
  return r;
}

function usageFor(body, r) {
  const inTok = inputTokensOverride ?? Math.ceil(JSON.stringify(body).length / 4);
  const out = r.kind === "truncated_empty" || r.kind === "truncated_tool" ? 4096 : r.reasoning ? 57 : r.text || r.tool ? 21 : 0;
  return { input: inTok, output: out, reasoning: r.reasoning ? 36 : 0, cacheRead: 345, cacheWrite: 12 };
}

const sseEvent = (res, event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
const sseData = (res, data) => res.write(`data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`);

// ---- Anthropic -----------------------------------------------------------------------
function anthropicReply(res, body, r) {
  const id = `msg_mock_${pad(r.n)}`;
  const content = [];
  if (r.reasoning !== null) {
    const thinking = script === "reasoning_omitted" ? "" : r.reasoning;
    content.push({ type: "thinking", thinking, signature: Buffer.from(`mock-signature:${r.n}:${sha(thinking + r.n).slice(0, 32)}`).toString("base64") });
  }
  if (r.tool) content.push({ type: "tool_use", id: `toolu_mock_${pad(r.n)}`, name: r.tool.name, input: r.tool.input, partial: r.tool.partial });
  if (r.text !== null) content.push({ type: "text", text: r.text });
  const stop_reason = { stop: "end_turn", tool: "tool_use", length: "max_tokens", refusal: "refusal", filter: "refusal" }[r.stop];
  const stop_details = r.stop === "refusal" || r.stop === "filter" ? { type: "refusal", category: "cyber", explanation: "Mock refusal for testing." } : null;
  const u = usageFor(body, r);
  const usage = { input_tokens: u.input, cache_creation_input_tokens: u.cacheWrite, cache_read_input_tokens: u.cacheRead, output_tokens: u.output };
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "request-id": `req_mock_${pad(r.n)}` });
  sseEvent(res, "message_start", { type: "message_start", message: { id, type: "message", role: "assistant", model: body.model, content: [], stop_reason: null, stop_sequence: null, usage: { ...usage, output_tokens: 1 } } });
  sseEvent(res, "ping", { type: "ping" });
  content.forEach((block, index) => {
    if (block.type === "thinking") {
      sseEvent(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "thinking", thinking: "", signature: "" } });
      if (block.thinking) sseEvent(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: block.thinking } });
      sseEvent(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "signature_delta", signature: block.signature } });
    } else if (block.type === "text") {
      sseEvent(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "text", text: "" } });
      sseEvent(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: block.text } });
    } else if (block.type === "tool_use") {
      sseEvent(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "tool_use", id: block.id, name: block.name, input: {} } });
      const js = block.partial ?? JSON.stringify(block.input);
      sseEvent(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: js.slice(0, 10) } });
      sseEvent(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: js.slice(10) } });
    }
    sseEvent(res, "content_block_stop", { type: "content_block_stop", index });
  });
  sseEvent(res, "message_delta", { type: "message_delta", delta: { stop_reason, stop_sequence: null, stop_details }, usage: { ...usage, output_tokens_details: { thinking_tokens: u.reasoning } } });
  sseEvent(res, "message_stop", { type: "message_stop" });
  res.end();
}

// ---- OpenAI Responses ----------------------------------------------------------------
function openaiTransformations(body) {
  const out = [];
  for (const item of Array.isArray(body.input) ? body.input : []) {
    if (item?.type === "reasoning" && (!item.encrypted_content || !issuedEncrypted.has(item.encrypted_content))) {
      out.push({ type: "reasoning", id: item.id, action: "removed", reason: item.encrypted_content ? "prefix_mismatch" : "missing_encrypted_content" });
    }
  }
  return out;
}

function openaiReply(res, body, r) {
  const respId = `resp_mock_${pad(r.n)}`;
  const items = [];
  if (r.reasoning !== null) {
    const enc = `gAAAAmock${sha("enc" + r.n).slice(0, 40)}`;
    issuedEncrypted.add(enc);
    items.push({ id: `rs_mock_${pad(r.n)}`, type: "reasoning", encrypted_content: enc, summary: [{ type: "summary_text", text: r.reasoning }] });
  }
  if (r.text !== null) items.push({ id: `msg_mock_${pad(r.n)}`, type: "message", status: "completed", role: "assistant", phase: "final_answer", content: [{ type: "output_text", text: r.text, annotations: [], logprobs: [] }] });
  if (r.refusal !== null) items.push({ id: `msg_mock_${pad(r.n)}`, type: "message", status: "completed", role: "assistant", content: [{ type: "refusal", refusal: r.refusal }] });
  if (r.tool) items.push({ id: `fc_mock_${pad(r.n)}`, type: "function_call", status: r.stop === "length" ? "incomplete" : "completed", arguments: r.tool.partial ?? JSON.stringify(r.tool.input), call_id: `call_mock_${pad(r.n)}`, name: r.tool.name });
  const u = usageFor(body, r);
  const status = r.stop === "length" || r.stop === "filter" ? "incomplete" : "completed";
  const incomplete_details = r.stop === "length" ? { reason: "max_output_tokens" } : r.stop === "filter" ? { reason: "content_filter" } : null;
  const base = { id: respId, object: "response", created_at: 1796600000 + r.n, model: body.model, store: body.store ?? true, instructions: body.instructions ?? null, reasoning: body.reasoning ?? null, tools: body.tools ?? [], temperature: 1.0, top_p: 0.98, service_tier: "default", prompt_cache_key: body.prompt_cache_key ?? null, safety_identifier: null, metadata: {}, user: null };
  const final = {
    ...base, status, incomplete_details, output: items, input_transformations: openaiTransformations(body), error: null,
    usage: { input_tokens: u.input + u.cacheRead, input_tokens_details: { cached_tokens: u.cacheRead, cache_write_tokens: u.cacheWrite }, output_tokens: u.output, output_tokens_details: { reasoning_tokens: u.reasoning }, total_tokens: u.input + u.cacheRead + u.output },
  };
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "x-request-id": `req_mock_${pad(r.n)}`, "openai-processing-ms": "5" });
  let seq = 0;
  const ev = (type, data) => sseEvent(res, type, { type, sequence_number: seq++, ...data });
  ev("response.created", { response: { ...base, status: "in_progress", output: [], usage: null } });
  ev("response.in_progress", { response: { ...base, status: "in_progress", output: [], usage: null } });
  items.forEach((item, output_index) => {
    if (item.type === "reasoning") {
      ev("response.output_item.added", { output_index, item: { id: item.id, type: "reasoning", summary: [] } });
      ev("response.reasoning_summary_part.added", { item_id: item.id, output_index, summary_index: 0, part: { type: "summary_text", text: "" } });
      ev("response.reasoning_summary_text.delta", { item_id: item.id, output_index, summary_index: 0, delta: item.summary[0].text });
      ev("response.reasoning_summary_text.done", { item_id: item.id, output_index, summary_index: 0, text: item.summary[0].text });
      ev("response.reasoning_summary_part.done", { item_id: item.id, output_index, summary_index: 0, part: item.summary[0] });
    } else if (item.type === "message") {
      ev("response.output_item.added", { output_index, item: { ...item, status: "in_progress", content: [] } });
      const part = item.content[0];
      if (part.type === "output_text") {
        ev("response.content_part.added", { item_id: item.id, output_index, content_index: 0, part: { ...part, text: "" } });
        ev("response.output_text.delta", { item_id: item.id, output_index, content_index: 0, delta: part.text, logprobs: [] });
        ev("response.output_text.done", { item_id: item.id, output_index, content_index: 0, text: part.text, logprobs: [] });
      } else {
        ev("response.content_part.added", { item_id: item.id, output_index, content_index: 0, part: { type: "refusal", refusal: "" } });
        ev("response.refusal.delta", { item_id: item.id, output_index, content_index: 0, delta: part.refusal });
        ev("response.refusal.done", { item_id: item.id, output_index, content_index: 0, refusal: part.refusal });
      }
      ev("response.content_part.done", { item_id: item.id, output_index, content_index: 0, part });
    } else if (item.type === "function_call") {
      ev("response.output_item.added", { output_index, item: { ...item, status: "in_progress", arguments: "" } });
      ev("response.function_call_arguments.delta", { item_id: item.id, output_index, delta: item.arguments.slice(0, 10) });
      ev("response.function_call_arguments.delta", { item_id: item.id, output_index, delta: item.arguments.slice(10) });
      ev("response.function_call_arguments.done", { item_id: item.id, output_index, arguments: item.arguments });
    }
    ev("response.output_item.done", { output_index, item });
  });
  ev(status === "completed" ? "response.completed" : "response.incomplete", { response: final });
  res.end();
}

// ---- Chat Completions ----------------------------------------------------------------
function compatReply(res, body, r) {
  const id = `chatcmpl-mock${pad(r.n)}`;
  const model = body.model;
  const chunk = (delta, finish_reason = null, extra = {}) => ({ id, object: "chat.completion.chunk", created: 1796600000 + r.n, model, choices: [{ index: 0, delta, finish_reason, logprobs: null }], ...extra });
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "x-request-id": `req_mock_${pad(r.n)}`, "x-inference-provider": "mockprovider" });
  sseData(res, chunk({ role: "assistant", content: "" }));
  if (r.reasoning !== null) sseData(res, chunk({ reasoning: r.reasoning }));
  if (r.text !== null) sseData(res, chunk({ content: r.text }));
  if (r.refusal !== null) sseData(res, chunk({ refusal: r.refusal }));
  if (r.tool) {
    const args = r.tool.partial ?? JSON.stringify(r.tool.input);
    sseData(res, chunk({ tool_calls: [{ index: 0, id: `call_mock_${pad(r.n)}`, type: "function", function: { name: r.tool.name, arguments: "" } }] }));
    sseData(res, chunk({ tool_calls: [{ index: 0, function: { arguments: args.slice(0, 10) } }] }));
    sseData(res, chunk({ tool_calls: [{ index: 0, function: { arguments: args.slice(10) } }] }));
  }
  const finish = { stop: "stop", tool: "tool_calls", length: "length", refusal: "stop", filter: "content_filter" }[r.stop];
  sseData(res, chunk({}, finish));
  const u = usageFor(body, r);
  sseData(res, { id, object: "chat.completion.chunk", created: 1796600000 + r.n, model, choices: [], usage: { prompt_tokens: u.input + u.cacheRead, completion_tokens: u.output, total_tokens: u.input + u.cacheRead + u.output, prompt_tokens_details: { cached_tokens: u.cacheRead }, completion_tokens_details: { reasoning_tokens: u.reasoning } } });
  sseData(res, "[DONE]");
  res.end();
}

function errorReply(res, api, kind) {
  const status = { http529: 529, http500: 500, http429: 429 }[kind];
  const headers = { "content-type": "application/json", ...(kind === "http429" ? { "retry-after": "2" } : {}) };
  const body = api === "anthropic"
    ? { type: "error", error: { type: kind === "http529" ? "overloaded_error" : kind === "http429" ? "rate_limit_error" : "api_error", message: kind === "http529" ? "Overloaded" : kind === "http429" ? "Rate limited" : "Internal server error" } }
    : { error: { message: kind === "http429" ? "Rate limited" : kind === "http529" ? "Overloaded" : "Internal server error", type: "server_error", code: null } };
  res.writeHead(status, headers);
  res.end(JSON.stringify(body));
}

const ROUTES = { "/anthropic/v1/messages": "anthropic", "/openai/v1/responses": "openai", "/compat/v1/chat/completions": "compat" };

const server = http.createServer((req, res) => {
  const chunks = [];
  req.on("data", (c) => chunks.push(c));
  req.on("end", async () => {
    const raw = Buffer.concat(chunks).toString("utf8");
    if (req.url === "/_control" && req.method === "POST") {
      const c = raw ? JSON.parse(raw) : {};
      if (c.script) script = c.script;
      if (Array.isArray(c.queue)) queue = [...c.queue];
      if (c.latencyMs !== undefined) latencyMs = c.latencyMs;
      if (c.inputTokens !== undefined) inputTokensOverride = c.inputTokens ?? undefined;
      if (c.resetCount) callNo = 0;
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ script, queue, latencyMs, inputTokensOverride, callNo }));
      return;
    }
    if (req.url === "/_health") { res.writeHead(200); res.end("ok"); return; }
    const api = ROUTES[req.url.split("?")[0]];
    if (!(req.method === "POST" && api)) {
      fs.appendFileSync(LOG, JSON.stringify({ ts: new Date().toISOString(), method: req.method, path: req.url, unexpected: true }) + "\n");
      res.writeHead(404); res.end(); return;
    }
    const n = ++callNo;
    let body = {};
    try { body = JSON.parse(raw); } catch {}
    const view = views[api](body);
    const kind = decideKind(view);
    const headers = {};
    for (const [k, v] of Object.entries(req.headers)) headers[k] = REDACT.has(k.toLowerCase()) ? `<redacted len=${String(v).length}>` : v;
    fs.appendFileSync(LOG, JSON.stringify({ ts: new Date().toISOString(), n, api, path: req.url, headers, kind, bodySha256: sha(raw), body }) + "\n");
    if (latencyMs > 0) await new Promise((r) => setTimeout(r, latencyMs));
    if (kind.startsWith("http")) return errorReply(res, api, kind);
    if (!body.stream) { res.writeHead(400, { "content-type": "application/json" }); res.end(JSON.stringify({ error: { message: "mock supports stream:true only" } })); return; }
    const r = buildReply(kind, view, n);
    ({ anthropic: anthropicReply, openai: openaiReply, compat: compatReply })[api](res, body, r);
  });
});
server.listen(PORT, "127.0.0.1", () => console.log(`mock listening on 127.0.0.1:${PORT} script=${script} log=${LOG}`));
