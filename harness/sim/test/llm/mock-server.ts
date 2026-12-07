// In-process mock of the three model APIs (adapted from harness/pi-spike/mock/server.mjs).
//   POST /anthropic/v1/messages       Anthropic Messages, SSE
//   POST /openai/v1/responses         OpenAI Responses, SSE
//   POST /compat/v1/chat/completions  OpenAI-compatible Chat Completions (the router), SSE
// Replies come from a FIFO queue of MockReply objects (shared by all APIs); an empty queue answers
// with plain text. Every request is kept with its raw body and headers.
import http from "node:http";
import type { AddressInfo } from "node:net";
import { getModel } from "../../src/llm/registry.ts";

export interface MockReply {
  text?: string;
  reasoning?: string;
  /** Tool calls; `args` is the raw argument string as the model produces it. */
  tools?: { name: string; args: string; caller?: unknown }[];
  /** end (default, or tool when tools are given), length (max tokens), refusal (model / stop_reason), filter (classifier). */
  stop?: "end" | "tool" | "length" | "refusal" | "filter";
  /** Plain HTTP error instead of a stream. */
  http?: { status: number; body?: unknown; headers?: Record<string, string> };
  /** Stream ends with an error event (Anthropic) / response.failed (Responses) after the first block. */
  streamError?: boolean;
  /** Close the stream without a terminal event. */
  cutStream?: boolean;
  /** Never answer (the request is recorded; the connection stays open until stop()). */
  hang?: boolean;
  /** Returned model id (default: the requested one, for the router its returned_model_ids form). */
  model?: string;
  /** Router: upstream provider reported in the chunks. */
  provider?: string | null;
  /** Router: usage.cost reported. */
  cost?: number;
  /** Anthropic: omit the thinking signature. Responses: omit encrypted_content. */
  unsigned?: boolean;
  /** Responses: input_transformations to report. */
  inputTransformations?: unknown[];
  usage?: { input?: number; output?: number; cacheRead?: number; cacheWrite?: number; reasoning?: number };
}

export interface MockRequest {
  n: number;
  api: "anthropic" | "openai" | "compat";
  path: string;
  headers: Record<string, string>;
  raw: string;
  body: Record<string, unknown>;
}

const ROUTES: Record<string, MockRequest["api"]> = {
  "/anthropic/v1/messages": "anthropic",
  "/openai/v1/responses": "openai",
  "/compat/v1/chat/completions": "compat",
};

const pad = (n: number): string => String(n).padStart(5, "0");

export class MockServer {
  readonly requests: MockRequest[] = [];
  queue: MockReply[] = [];
  /** Router replies report this model id unless a reply says otherwise. */
  /** As the router does: the registry's returned id for the model, and the pinned upstream. */
  routerModel: (requested: string) => string = (m) => getModel(m.split(":")[0]!).returnedModelIds[0] ?? m;
  routerProvider: (requested: string) => string | null = (m) => getModel(m.split(":")[0]!).servedBy;
  private server: http.Server | null = null;
  private port = 0;

  async start(): Promise<this> {
    this.server = http.createServer((req, res) => this.handle(req, res));
    await new Promise<void>((r) => this.server!.listen(0, "127.0.0.1", () => r()));
    this.port = (this.server.address() as AddressInfo).port;
    return this;
  }

  async stop(): Promise<void> {
    const closed = new Promise<void>((r) => this.server?.close(() => r()));
    this.server?.closeAllConnections?.();
    await closed;
  }

  get baseUrls(): { anthropic: string; openai: string; hf: string } {
    const b = `http://127.0.0.1:${this.port}`;
    return { anthropic: `${b}/anthropic`, openai: `${b}/openai/v1`, hf: `${b}/compat/v1` };
  }

  reset(): void {
    this.requests.length = 0;
    this.queue = [];
  }

  private handle(req: http.IncomingMessage, res: http.ServerResponse): void {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const api = ROUTES[(req.url ?? "").split("?")[0]!];
      if (req.method !== "POST" || !api) {
        res.writeHead(404);
        res.end();
        return;
      }
      const headers: Record<string, string> = {};
      for (const [k, v] of Object.entries(req.headers)) headers[k] = String(v);
      let body: Record<string, unknown> = {};
      try {
        body = JSON.parse(raw) as Record<string, unknown>;
      } catch {
        /* recorded as is */
      }
      const n = this.requests.length + 1;
      this.requests.push({ n, api, path: req.url ?? "", headers, raw, body });
      const r = this.queue.shift() ?? { text: `Acknowledged (reply ${n}).` };
      if (r.hang) return;
      if (r.http) {
        res.writeHead(r.http.status, { "content-type": "application/json", ...(r.http.headers ?? {}) });
        res.end(JSON.stringify(r.http.body ?? { error: { type: "api_error", message: "mock error" } }));
        return;
      }
      if (api === "anthropic") anthropicReply(res, body, r, n);
      else if (api === "openai") openaiReply(res, body, r, n);
      else compatReply(res, body, r, n, this);
    });
  }
}

function usageOf(r: MockReply): Required<NonNullable<MockReply["usage"]>> {
  const u = r.usage ?? {};
  return { input: u.input ?? 1000, output: u.output ?? 50, cacheRead: u.cacheRead ?? 0, cacheWrite: u.cacheWrite ?? 0, reasoning: u.reasoning ?? (r.reasoning ? 20 : 0) };
}

const sse = (res: http.ServerResponse, event: string | null, data: unknown): void => {
  res.write(`${event ? `event: ${event}\n` : ""}data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`);
};

function stopOf(r: MockReply): NonNullable<MockReply["stop"]> {
  return r.stop ?? (r.tools && r.tools.length > 0 ? "tool" : "end");
}

function anthropicReply(res: http.ServerResponse, body: Record<string, unknown>, r: MockReply, n: number): void {
  const stop = stopOf(r);
  const u = usageOf(r);
  const usage = { input_tokens: u.input, cache_creation_input_tokens: u.cacheWrite, cache_read_input_tokens: u.cacheRead, output_tokens: u.output };
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "request-id": `req_mock_${pad(n)}` });
  sse(res, "message_start", { type: "message_start", message: { id: `msg_mock_${pad(n)}`, type: "message", role: "assistant", model: r.model ?? body.model, content: [], stop_reason: null, stop_sequence: null, usage: { ...usage, output_tokens: 1 } } });
  sse(res, "ping", { type: "ping" });
  let index = 0;
  if (r.reasoning !== undefined && stop !== "filter") {
    sse(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "thinking", thinking: "", signature: "" } });
    sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "thinking_delta", thinking: r.reasoning } });
    if (!r.unsigned) sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "signature_delta", signature: Buffer.from(`mock-signature:${n}`).toString("base64") } });
    sse(res, "content_block_stop", { type: "content_block_stop", index });
    index++;
  }
  if (r.streamError) {
    sse(res, "error", { type: "error", error: { type: "overloaded_error", message: "Overloaded" } });
    res.end();
    return;
  }
  if (r.text !== undefined && stop !== "filter") {
    sse(res, "content_block_start", { type: "content_block_start", index, content_block: { type: "text", text: "" } });
    if (r.text !== "") sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "text_delta", text: r.text } });
    sse(res, "content_block_stop", { type: "content_block_stop", index });
    index++;
  }
  for (const [i, t] of (stop === "filter" ? [] : (r.tools ?? [])).entries()) {
    const start: Record<string, unknown> = { type: "tool_use", id: `toolu_mock_${pad(n)}_${i}`, name: t.name, input: {} };
    if (t.caller !== undefined) start.caller = t.caller;
    sse(res, "content_block_start", { type: "content_block_start", index, content_block: start });
    sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: t.args.slice(0, 7) } });
    sse(res, "content_block_delta", { type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: t.args.slice(7) } });
    sse(res, "content_block_stop", { type: "content_block_stop", index });
    index++;
  }
  if (r.cutStream) {
    res.end();
    return;
  }
  const stop_reason = { end: "end_turn", tool: "tool_use", length: "max_tokens", refusal: "refusal", filter: "refusal" }[stop];
  const stop_details = stop === "refusal" || stop === "filter" ? { type: "refusal", category: "cyber", explanation: "Mock refusal." } : null;
  sse(res, "message_delta", { type: "message_delta", delta: { stop_reason, stop_sequence: null, stop_details }, usage: { ...usage, output_tokens_details: { thinking_tokens: u.reasoning } } });
  sse(res, "message_stop", { type: "message_stop" });
  res.end();
}

function openaiReply(res: http.ServerResponse, body: Record<string, unknown>, r: MockReply, n: number): void {
  const stop = stopOf(r);
  const u = usageOf(r);
  const items: Record<string, unknown>[] = [];
  if (r.reasoning !== undefined) {
    const item: Record<string, unknown> = { id: `rs_mock_${pad(n)}`, type: "reasoning", summary: [{ type: "summary_text", text: r.reasoning }] };
    if (!r.unsigned) item.encrypted_content = `gAAAAmock${pad(n)}`;
    items.push(item);
  }
  if (stop !== "filter") {
    if (r.text !== undefined) items.push({ id: `msg_mock_${pad(n)}`, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: r.text, annotations: [], logprobs: [] }] });
    if (stop === "refusal") items.push({ id: `msg_mock_r${pad(n)}`, type: "message", status: "completed", role: "assistant", content: [{ type: "refusal", refusal: "I can't help with that." }] });
    for (const [i, t] of (r.tools ?? []).entries()) {
      const cut = stop === "length" && i === (r.tools?.length ?? 0) - 1;
      items.push({ id: `fc_mock_${pad(n)}_${i}`, type: "function_call", status: cut ? "incomplete" : "completed", arguments: t.args, call_id: `call_mock_${pad(n)}_${i}`, name: t.name });
    }
  }
  const status = stop === "length" || stop === "filter" ? "incomplete" : "completed";
  const incomplete_details = stop === "length" ? { reason: "max_output_tokens" } : stop === "filter" ? { reason: "content_filter" } : null;
  const base = { id: `resp_mock_${pad(n)}`, object: "response", created_at: 1796600000 + n, model: r.model ?? body.model, store: false, metadata: {} };
  const final = {
    ...base,
    status,
    incomplete_details,
    output: items,
    input_transformations: r.inputTransformations ?? [],
    error: null,
    usage: {
      input_tokens: u.input + u.cacheRead,
      input_tokens_details: { cached_tokens: u.cacheRead },
      output_tokens: u.output,
      output_tokens_details: { reasoning_tokens: u.reasoning },
      total_tokens: u.input + u.cacheRead + u.output,
    },
  };
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "x-request-id": `req_mock_${pad(n)}` });
  let seq = 0;
  const ev = (type: string, data: Record<string, unknown>): void => sse(res, type, { type, sequence_number: seq++, ...data });
  ev("response.created", { response: { ...base, status: "in_progress", output: [], usage: null } });
  items.forEach((item, output_index) => {
    ev("response.output_item.added", { output_index, item: { ...item, status: "in_progress" } });
    if (item.type === "function_call") {
      const a = String(item.arguments);
      ev("response.function_call_arguments.delta", { item_id: item.id, output_index, delta: a.slice(0, 7) });
      ev("response.function_call_arguments.delta", { item_id: item.id, output_index, delta: a.slice(7) });
    }
    ev("response.output_item.done", { output_index, item });
  });
  if (r.cutStream) {
    res.end();
    return;
  }
  if (r.streamError) {
    ev("response.failed", { response: { ...final, status: "failed", error: { code: "server_error", message: "mock failure" } } });
    res.end();
    return;
  }
  ev(status === "completed" ? "response.completed" : "response.incomplete", { response: final });
  res.end();
}

function compatReply(res: http.ServerResponse, body: Record<string, unknown>, r: MockReply, n: number, mock: MockServer): void {
  const stop = stopOf(r);
  const u = usageOf(r);
  const id = `gen-mock-${pad(n)}`;
  const model = r.model ?? mock.routerModel(String(body.model));
  const provider = r.provider === undefined ? mock.routerProvider(String(body.model)) : r.provider;
  const extra = provider === null ? {} : { provider };
  const chunk = (delta: Record<string, unknown>, finish_reason: string | null = null): Record<string, unknown> => ({
    id,
    object: "chat.completion.chunk",
    created: 1796600000 + n,
    model,
    ...extra,
    choices: [{ index: 0, delta, finish_reason, native_finish_reason: finish_reason, logprobs: null }],
  });
  res.writeHead(200, { "content-type": "text/event-stream; charset=utf-8", "x-request-id": `req_mock_${pad(n)}` });
  sse(res, null, chunk({ role: "assistant", content: "" }));
  if (r.reasoning !== undefined) {
    // As the router streams it: both reasoning fields, and reasoning_details fragments by index.
    const half = Math.ceil(r.reasoning.length / 2);
    for (const part of [r.reasoning.slice(0, half), r.reasoning.slice(half)]) {
      sse(res, null, chunk({ reasoning: part, reasoning_content: part, reasoning_details: [{ type: "reasoning.text", text: part, format: "unknown", index: 0 }] }));
    }
  }
  if (r.text !== undefined && stop !== "filter") sse(res, null, chunk({ content: r.text }));
  if (stop === "refusal") sse(res, null, chunk({ refusal: "I can't help with that." }));
  for (const [i, t] of (stop === "filter" ? [] : (r.tools ?? [])).entries()) {
    sse(res, null, chunk({ tool_calls: [{ index: i, id: `call_mock_${pad(n)}_${i}`, type: "function", function: { name: t.name, arguments: "" } }] }));
    sse(res, null, chunk({ tool_calls: [{ index: i, function: { arguments: t.args.slice(0, 7) } }] }));
    sse(res, null, chunk({ tool_calls: [{ index: i, function: { arguments: t.args.slice(7) } }] }));
  }
  if (r.cutStream) {
    res.end();
    return;
  }
  const finish = { end: "stop", tool: "tool_calls", length: "length", refusal: "stop", filter: "content_filter" }[stop];
  sse(res, null, chunk({}, finish));
  const usage: Record<string, unknown> = {
    prompt_tokens: u.input + u.cacheRead,
    completion_tokens: u.output,
    total_tokens: u.input + u.cacheRead + u.output,
    prompt_tokens_details: { cached_tokens: u.cacheRead },
    completion_tokens_details: { reasoning_tokens: u.reasoning },
  };
  if (r.cost !== undefined) usage.cost = r.cost;
  sse(res, null, { id, object: "chat.completion.chunk", created: 1796600000 + n, model, ...extra, choices: [], usage });
  sse(res, null, "[DONE]");
  res.end();
}
