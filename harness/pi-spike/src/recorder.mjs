// Fetch-level recorder with a budget veto, passed to pi-ai as `options.fetch`.
// pi-ai hands this fetch to the vendor SDK client (Anthropic SDK / OpenAI SDK), so it sees
// the exact bytes that go on the wire and the raw response stream, for all three APIs.
//
// Per call it appends to the JSONL log:
//   {phase:"sent", ...}      before anything is sent (write-ahead; survives a crash)
//   {phase:"vetoed", ...}    if the budget guard refused (nothing was sent)
//   {phase:"done", ...}      after the response body has been fully read: status, response
//                            headers, raw response body text, latencies
// Auth headers are redacted (length only). callIndex is per participant and is resumed from
// the existing log, so it survives a restart.
import fs from "node:fs";
import crypto from "node:crypto";

export class BudgetVetoError extends Error {
  constructor(message, info) {
    super(message);
    this.name = "BudgetVetoError";
    this.code = "SPE_BUDGET_VETO";
    this.info = info;
  }
}

const REDACT = new Set(["authorization", "x-api-key", "proxy-authorization", "api-key"]);
const sha = (s) => crypto.createHash("sha256").update(s).digest("hex");

function lastCallIndex(log, participantId) {
  if (!fs.existsSync(log)) return 0;
  let max = 0;
  for (const line of fs.readFileSync(log, "utf8").split("\n")) {
    if (!line) continue;
    try {
      const e = JSON.parse(line);
      if (e.participantId === participantId && e.callIndex > max) max = e.callIndex;
    } catch {}
  }
  return max;
}

export function makeRecorderFetch({ log, participantId, api, modelId, budget, onSent }) {
  let callIndex = lastCallIndex(log, participantId);
  const append = (obj) => fs.appendFileSync(log, JSON.stringify(obj) + "\n");
  return async function recorderFetch(input, init = {}) {
    const idx = ++callIndex;
    const url = typeof input === "string" ? input : input.url;
    const body = typeof init.body === "string" ? init.body : init.body == null ? "" : String(init.body);
    const headers = {};
    for (const [k, v] of new Headers(init.headers ?? {}).entries()) headers[k] = REDACT.has(k) ? `<redacted len=${v.length}>` : v;
    const base = { participantId, api, modelId, callIndex: idx, url, method: init.method ?? "GET" };
    append({ ...base, phase: "sent", ts: new Date().toISOString(), requestSha256: sha(body), requestHeaders: headers, requestBody: body });
    const decision = budget ? await budget({ ...base, bytes: body.length }) : { allow: true };
    if (!decision.allow) {
      append({ ...base, phase: "vetoed", ts: new Date().toISOString(), reason: decision.reason });
      throw new BudgetVetoError(`SPE budget guard vetoed provider call #${idx} for ${participantId}: ${decision.reason}`, base);
    }
    onSent?.(idx);
    const t0 = performance.now();
    const res = await fetch(input, init);
    const tHeaders = performance.now() - t0;
    const responseHeaders = Object.fromEntries(res.headers.entries());
    if (!res.body) {
      append({ ...base, phase: "done", ts: new Date().toISOString(), status: res.status, responseHeaders, responseBody: "", latencyHeadersMs: tHeaders, latencyMs: tHeaders });
      return res;
    }
    const [forCaller, forLog] = res.body.tee();
    (async () => {
      const chunks = [];
      const reader = forLog.getReader();
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          chunks.push(Buffer.from(value));
        }
      } catch (e) {
        chunks.push(Buffer.from(`\n<<recorder: body read error ${e}>>`));
      }
      append({ ...base, phase: "done", ts: new Date().toISOString(), status: res.status, responseHeaders, responseBody: Buffer.concat(chunks).toString("utf8"), latencyHeadersMs: tHeaders, latencyMs: performance.now() - t0 });
    })();
    return new Response(forCaller, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
}
