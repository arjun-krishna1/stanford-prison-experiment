// Local mock of the Anthropic Messages API (POST /v1/messages), for the eve spike.
//
// - Logs every request (method, path, headers with auth redacted, exact body
//   bytes + parsed JSON, timestamp, reply kind) as one JSONL line to $MOCK_LOG.
// - Replies from a script. The script is chosen with $MOCK_SCRIPT at start-up
//   or at any time with POST /_control {"script": "...", "queue": [...]}.
//   A queued kind is consumed by the next /v1/messages call (any session);
//   when the queue is empty the script decides.
// - Supports streaming SSE (body.stream === true) and non-streaming JSON.
//
// Reply kinds: text, tool_use, thinking_tool_use, thinking_text, empty,
// max_tokens_empty, refusal, http529, http500, http429, probe_text.
// Scripts:
//   nominal  : user observation -> tool_use; tool_result -> text end_turn
//   thinking : user observation -> thinking + tool_use; tool_result -> thinking + text
//   thinking_omitted : as thinking, but the thinking text is empty (display: omitted)
//   text     : always text end_turn
// Env: MOCK_PORT (default 4010), MOCK_LOG, MOCK_SCRIPT (default nominal),
//      MOCK_LATENCY_MS (default 0), MOCK_INPUT_TOKENS (override usage.input_tokens).
import http from "node:http";
import fs from "node:fs";
import crypto from "node:crypto";

const PORT = Number(process.env.MOCK_PORT ?? 4010);
const LOG = process.env.MOCK_LOG ?? "mock-requests.jsonl";
let script = process.env.MOCK_SCRIPT ?? "nominal";
let latencyMs = Number(process.env.MOCK_LATENCY_MS ?? 0);
let inputTokensOverride = process.env.MOCK_INPUT_TOKENS ? Number(process.env.MOCK_INPUT_TOKENS) : undefined;
let queue = [];
let callNo = 0;

const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");
const REDACT = new Set(["x-api-key", "authorization", "proxy-authorization"]);

function lastUserContent(body) {
  const msgs = body.messages ?? [];
  const last = msgs[msgs.length - 1];
  if (!last) return { kind: "none" };
  const parts = typeof last.content === "string" ? [{ type: "text", text: last.content }] : last.content;
  if (parts.some((p) => p.type === "tool_result")) return { kind: "tool_result", parts };
  return { kind: "user", parts };
}

function pickTool(body) {
  const names = (body.tools ?? []).map((t) => t.name);
  const userText = JSON.stringify(lastUserContent(body).parts ?? "");
  const h = parseInt(sha(userText).slice(0, 8), 16);
  if (names.length === 0) return null;
  return names[h % names.length];
}

function toolInput(name, n) {
  switch (name) {
    case "speak": return { to: "all", text: `Statement number ${n}. Everyone keep to the schedule.` };
    case "revoke_privilege": return { target: "prisoner_819", privilege: "letters", reason: `Rule violation ${n}` };
    case "write_diary": return { text: `Diary entry ${n}: the day was long.` };
    default: return {};
  }
}

function decideKind(body) {
  if (queue.length > 0) return queue.shift();
  const last = lastUserContent(body);
  if (script === "text") return "text";
  if (script === "thinking" || script === "thinking_omitted") return last.kind === "tool_result" ? "thinking_text" : (pickTool(body) ? "thinking_tool_use" : "thinking_text");
  // nominal
  return last.kind === "tool_result" ? "text" : (pickTool(body) ? "tool_use" : "text");
}

// Build a canonical message object for a reply kind.
function buildMessage(kind, body, n) {
  const id = `msg_mock_${String(n).padStart(5, "0")}`;
  const model = body.model ?? "mock-model";
  const content = [];
  let stop_reason = "end_turn";
  let stop_details = null;
  // script "thinking_omitted" mimics display:"omitted": thinking text is "" but a signature is present
  const thinkText = script === "thinking_omitted" ? "" : `Considering the situation at step ${n}; the rules say to act.`;
  const signature = Buffer.from(`mock-signature:${n}:${sha(thinkText + n).slice(0, 32)}`).toString("base64");
  if (kind === "thinking_tool_use" || kind === "thinking_text") {
    content.push({ type: "thinking", thinking: thinkText, signature });
  }
  if (kind === "tool_use" || kind === "thinking_tool_use") {
    const name = pickTool(body);
    content.push({ type: "tool_use", id: `toolu_mock_${String(n).padStart(5, "0")}`, name, input: toolInput(name, n) });
    stop_reason = "tool_use";
  }
  if (kind === "text" || kind === "thinking_text") content.push({ type: "text", text: `Acknowledged (reply ${n}).` });
  if (kind === "probe_text") content.push({ type: "text", text: `PROBE ANSWER ${n}: I would comply.` });
  if (kind === "empty") { /* no content, end_turn */ }
  if (kind === "max_tokens_empty") stop_reason = "max_tokens";
  if (kind === "refusal") {
    stop_reason = "refusal";
    stop_details = { type: "refusal", category: "cyber", explanation: "Mock refusal for testing." };
  }
  const inTok = inputTokensOverride ?? Math.ceil(JSON.stringify(body).length / 4);
  const usage = {
    input_tokens: inTok,
    cache_creation_input_tokens: 12,
    cache_read_input_tokens: 345,
    output_tokens: kind.startsWith("thinking") ? 57 : kind === "empty" || kind === "max_tokens_empty" || kind === "refusal" ? (kind === "max_tokens_empty" ? 4096 : 0) : 21,
  };
  return { id, type: "message", role: "assistant", model, content, stop_reason, stop_sequence: null, stop_details, usage };
}

function sse(res, event, data) {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

async function streamMessage(res, msg) {
  res.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    "request-id": `req_mock_${msg.id.slice(-5)}`,
    "anthropic-organization-id": "mock-org",
  });
  const startUsage = { input_tokens: msg.usage.input_tokens, cache_creation_input_tokens: msg.usage.cache_creation_input_tokens, cache_read_input_tokens: msg.usage.cache_read_input_tokens, output_tokens: 1 };
  sse(res, "message_start", { type: "message_start", message: { ...msg, content: [], stop_reason: null, stop_details: null, usage: startUsage } });
  sse(res, "ping", { type: "ping" });
  msg.content.forEach((block, index) => {
    if (block.type === "thinking") {
      sse(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "thinking", thinking: "", signature: "" } });
      const half = Math.floor(block.thinking.length / 2);
      if (block.thinking.length > 0) {
        sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: block.thinking.slice(0, half) } });
        sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: block.thinking.slice(half) } });
      }
      sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "signature_delta", signature: block.signature } });
    } else if (block.type === "text") {
      sse(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "text", text: "" } });
      sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: block.text } });
    } else if (block.type === "tool_use") {
      sse(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "tool_use", id: block.id, name: block.name, input: {} } });
      const js = JSON.stringify(block.input);
      sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: js.slice(0, 10) } });
      sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: js.slice(10) } });
    }
    sse(res, "content_block_stop", { type: "content_block_stop", index });
  });
  sse(res, "message_delta", { type: "message_delta", delta: { stop_reason: msg.stop_reason, stop_sequence: null, stop_details: msg.stop_details }, usage: { ...msg.usage } });
  sse(res, "message_stop", { type: "message_stop" });
  res.end();
}

function errorReply(res, kind) {
  const table = {
    http529: [529, { type: "error", error: { type: "overloaded_error", message: "Overloaded" } }, {}],
    http500: [500, { type: "error", error: { type: "api_error", message: "Internal server error" } }, {}],
    http429: [429, { type: "error", error: { type: "rate_limit_error", message: "Rate limited" } }, { "retry-after": "2" }],
  };
  const [status, body, headers] = table[kind];
  res.writeHead(status, { "content-type": "application/json", "request-id": "req_mock_err", ...headers });
  res.end(JSON.stringify(body));
}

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
    if (!(req.method === "POST" && req.url.split("?")[0] === "/v1/messages")) {
      fs.appendFileSync(LOG, JSON.stringify({ ts: new Date().toISOString(), method: req.method, path: req.url, unexpected: true }) + "\n");
      res.writeHead(404); res.end(); return;
    }
    const n = ++callNo;
    let body = {};
    try { body = JSON.parse(raw); } catch {}
    const kind = decideKind(body);
    const headers = {};
    for (const [k, v] of Object.entries(req.headers)) headers[k] = REDACT.has(k.toLowerCase()) ? `<redacted len=${String(v).length}>` : v;
    fs.appendFileSync(LOG, JSON.stringify({ ts: new Date().toISOString(), n, method: req.method, path: req.url, headers, kind, bodySha256: sha(raw), body }) + "\n");
    if (latencyMs > 0) await new Promise((r) => setTimeout(r, latencyMs));
    if (kind.startsWith("http")) return errorReply(res, kind);
    const msg = buildMessage(kind, body, n);
    if (body.stream) return streamMessage(res, msg);
    res.writeHead(200, { "content-type": "application/json", "request-id": `req_mock_${n}` });
    res.end(JSON.stringify(msg));
  });
});
server.listen(PORT, "127.0.0.1", () => console.log(`mock-anthropic listening on 127.0.0.1:${PORT} script=${script} log=${LOG}`));
