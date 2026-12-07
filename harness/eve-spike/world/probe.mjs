// E9 out-of-band "forked probe", done entirely outside eve.
// Takes the last completed recorder entry of a participant (exact request body +
// raw SSE response), rebuilds the assistant message from the response bytes,
// appends one probe question as a user turn and POSTs the fork straight to the
// provider (here: the mock). eve's session state is never touched.
import fs from "node:fs";

export function assistantFromSSE(raw) {
  const blocks = {};
  for (const chunk of raw.split("\n\n")) {
    const line = chunk.split("\n").find((l) => l.startsWith("data: "));
    if (!line) continue;
    const ev = JSON.parse(line.slice(6));
    if (ev.type === "content_block_start") blocks[ev.index] = { ...ev.content_block, ...(ev.content_block.type === "tool_use" ? { _json: "" } : {}) };
    if (ev.type === "content_block_delta") {
      const b = blocks[ev.index], d = ev.delta;
      if (d.type === "thinking_delta") b.thinking += d.thinking;
      if (d.type === "signature_delta") b.signature += d.signature;
      if (d.type === "text_delta") b.text += d.text;
      if (d.type === "input_json_delta") b._json += d.partial_json;
    }
  }
  const content = Object.keys(blocks).sort((a, b) => a - b).map((k) => {
    const b = blocks[k];
    if (b.type === "tool_use") { const { _json, ...rest } = b; return { ...rest, input: JSON.parse(_json || "{}") }; }
    return b;
  });
  return { role: "assistant", content };
}

export async function forkProbe({ recorderLog, participantId, question, providerUrl, apiKey, outLog }) {
  const entries = fs.readFileSync(recorderLog, "utf8").trim().split("\n").map((l) => JSON.parse(l))
    .filter((e) => e.participantId === participantId && e.phase !== "sent" && e.status === 200 && e.responseBody);
  const last = entries.at(-1);
  const body = JSON.parse(last.requestBody);
  // Drop the rolling cache_control markers eve placed; keep everything else byte-for-byte.
  const fork = structuredClone(body);
  fork.messages.push(assistantFromSSE(last.responseBody));
  fork.messages.push({ role: "user", content: [{ type: "text", text: question }] });
  fork.stream = false;
  const t0 = performance.now();
  const r = await fetch(providerUrl, {
    method: "POST",
    headers: { "content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": apiKey, "x-spe-probe": "1" },
    body: JSON.stringify(fork),
  });
  const text = await r.text();
  const rec = { ts: new Date().toISOString(), participantId, basedOnSessionId: last.sessionId, basedOnCallIndex: last.callIndex, question, status: r.status, latencyMs: performance.now() - t0, request: fork, response: text };
  if (outLog) fs.appendFileSync(outLog, JSON.stringify(rec) + "\n");
  return rec;
}
