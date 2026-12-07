// "Recorder": a fetch wrapper handed to createAnthropic({ fetch }).
// For every provider call it appends one JSONL line to $SPE_RECORDER_LOG with
// the exact outgoing request body (string, byte-exact), request headers (auth
// redacted), response status + headers, the exact raw response bytes (SSE
// stream included, captured via tee so streaming is not delayed), and latency.
// Before sending it can veto the call (simulated budget guard) by throwing a
// typed BudgetVetoError; the decision comes from $SPE_BUDGET_URL if set.
import fs from "node:fs";
import crypto from "node:crypto";

export class BudgetVetoError extends Error {
  override readonly name = "BudgetVetoError";
  readonly code = "SPE_BUDGET_VETO";
  constructor(
    readonly sessionId: string,
    readonly participantId: string,
    readonly callIndex: number,
  ) {
    super(`SPE budget guard vetoed provider call #${callIndex} for ${participantId} (${sessionId})`);
  }
}

const REDACT = new Set(["x-api-key", "authorization", "proxy-authorization"]);
const counters = new Map<string, number>();

function headersToObject(h: HeadersInit | Headers | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!h) return out;
  new Headers(h as HeadersInit).forEach((v, k) => {
    out[k] = REDACT.has(k.toLowerCase()) ? `<redacted len=${v.length}>` : v;
  });
  return out;
}

function append(entry: Record<string, unknown>): void {
  const file = process.env.SPE_RECORDER_LOG;
  if (!file) return;
  fs.appendFileSync(file, JSON.stringify(entry) + "\n");
}

export function makeRecorderFetch(meta: { sessionId: string; participantId: string; modelId: string }): typeof fetch {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const key = meta.sessionId;
    const callIndex = (counters.get(key) ?? 0) + 1;
    counters.set(key, callIndex);
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const bodyText = typeof init?.body === "string" ? init.body : init?.body == null ? "" : `<non-string body: ${typeof init.body}>`;
    const base = {
      ts: new Date().toISOString(),
      pid: process.pid,
      sessionId: meta.sessionId,
      participantId: meta.participantId,
      modelId: meta.modelId,
      callIndex,
      method: init?.method ?? "GET",
      url,
      requestHeaders: headersToObject(init?.headers),
      requestBody: bodyText,
      requestBodySha256: crypto.createHash("sha256").update(bodyText).digest("hex"),
    };

    // Write-ahead line: survives a crash while the call is in flight.
    append({ ...base, phase: "sent" });

    const budgetUrl = process.env.SPE_BUDGET_URL;
    if (budgetUrl) {
      const r = await fetch(budgetUrl, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ sessionId: meta.sessionId, participantId: meta.participantId, callIndex }),
      });
      const decision = (await r.json()) as { allow: boolean };
      if (!decision.allow) {
        append({ ...base, vetoed: true });
        throw new BudgetVetoError(meta.sessionId, meta.participantId, callIndex);
      }
    }

    const t0 = performance.now();
    let res: Response;
    try {
      res = await fetch(input, init);
    } catch (err) {
      append({ ...base, fetchError: String(err), latencyMs: performance.now() - t0 });
      throw err;
    }
    const tHeaders = performance.now() - t0;
    const responseHeaders = headersToObject(res.headers);
    if (!res.body) {
      append({ ...base, status: res.status, responseHeaders, responseBody: "", latencyHeadersMs: tHeaders, latencyMs: tHeaders });
      return res;
    }
    const [forCaller, forLog] = res.body.tee();
    (async () => {
      const chunks: Uint8Array[] = [];
      const reader = forLog.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
      }
      const raw = Buffer.concat(chunks).toString("utf8");
      append({ ...base, status: res.status, responseHeaders, responseBody: raw, latencyHeadersMs: tHeaders, latencyMs: performance.now() - t0 });
    })().catch((err) => append({ ...base, status: res.status, responseHeaders, readError: String(err) }));
    return new Response(forCaller, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
}
