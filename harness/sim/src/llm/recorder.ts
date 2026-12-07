// The fetch-level recorder, passed to Pi as `options.fetch`. Pi hands it to the vendor SDK, so it
// sees the exact bytes that go on the wire and the raw response stream.
//
// For every attempt, in order:
//   1. integrity check: the outgoing body must be exactly the request we built, its history must
//      be the agent's previous history plus the items we registered, and a retry must carry the
//      identical bytes; otherwise HistoryIntegrityError and nothing is sent;
//   2. budget guard: may veto (BudgetExceededError) and nothing is sent;
//   3. write-ahead `sent` record in <runDir>/wire.jsonl;
//   4. the request; the raw response body is teed and written as a `done` record when complete.
// Credentials never reach the log: authorization-type headers are dropped (only their names are
// listed), and headers an SDK would add from the environment (organisation/project ids, custom
// header variables) are removed from the request itself.
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { HistoryIntegrityError } from "../contract.ts";
import { canonicalJson, firstDifference, sha256Text, stripCacheMarkers } from "../trace/canonical.ts";
import type { ApiName } from "./registry.ts";
import { historyOfBody } from "./request.ts";

const AUTH_HEADERS = new Set(["authorization", "x-api-key", "proxy-authorization", "api-key", "cookie"]);
const ENV_HEADER_VARS = ["ANTHROPIC_CUSTOM_HEADERS", "OPENAI_CUSTOM_HEADERS"];
const ALWAYS_DROPPED = ["openai-organization", "openai-project"];

export class WireLog {
  readonly path: string | null;
  constructor(path: string | null) {
    this.path = path;
    if (path) mkdirSync(dirname(path), { recursive: true });
  }
  append(rec: Record<string, unknown>): void {
    if (!this.path) return;
    appendFileSync(this.path, JSON.stringify({ ts: new Date().toISOString(), ...rec }) + "\n");
  }
}

export interface AttemptSpec {
  runId: string | null;
  agentId: string;
  callIndex: number;
  purpose: "call" | "probe";
  attempt: number;
  api: ApiName;
  hasSystem: boolean;
  /** The body we built (Pi's payload is replaced by it in the payload hook). */
  expectedBody: Record<string, unknown>;
  /**
   * The exact bytes to send (our serialisation of expectedBody, with the model's raw tool-input
   * strings spliced in). The SDK's serialisation is checked and then replaced by these bytes.
   */
  wireBody: string | null;
  /** History of the agent's previous request. */
  previousHistory: readonly unknown[];
  /** Items registered since then (the appended response and the new turn's items). */
  registered: readonly unknown[];
  /** SHA-256 of the first attempt's bytes, for retries. */
  firstBodySha: string | null;
  /** Throws BudgetExceededError to veto. */
  budget: (body: Record<string, unknown>) => void;
}

export interface AttemptOutcome {
  fetched: boolean;
  vetoed: Error | null;
  integrity: HistoryIntegrityError | null;
  networkError: unknown;
  status: number | null;
  headers: Record<string, string>;
  bodySha: string | null;
  raw: Promise<string> | null;
  startedAt: number;
  latencyMs: number;
}

function droppedHeaderNames(env: NodeJS.ProcessEnv): Set<string> {
  const out = new Set(ALWAYS_DROPPED);
  for (const v of ENV_HEADER_VARS) {
    for (const line of (env[v] ?? "").split("\n")) {
      const name = line.split(":", 1)[0]?.trim().toLowerCase();
      if (line.includes(":") && name && !AUTH_HEADERS.has(name)) out.add(name);
    }
  }
  return out;
}

/** Check an outgoing body against what the session registered. Returns a problem or null. */
export function integrityProblem(spec: AttemptSpec, body: Record<string, unknown>): string | null {
  const outgoing = stripCacheMarkers(historyOfBody(spec.api, body, spec.hasSystem));
  const prev = stripCacheMarkers([...spec.previousHistory]);
  if (outgoing.length < prev.length) return `history shrank from ${prev.length} to ${outgoing.length} items`;
  for (let i = 0; i < prev.length; i++) {
    if (canonicalJson(outgoing[i]) !== canonicalJson(prev[i])) {
      return `history item ${i} differs from the previous request (${firstDifference(prev[i], outgoing[i], `history[${i}]`)})`;
    }
  }
  const added = outgoing.slice(prev.length);
  const registered = stripCacheMarkers([...spec.registered]);
  if (canonicalJson(added) !== canonicalJson(registered)) {
    return `items after the previous history are not the registered ones (${firstDifference(registered, added, "added") ?? "?"})`;
  }
  if (canonicalJson(body) !== canonicalJson(spec.expectedBody)) {
    return `request differs from the one built for this agent (${firstDifference(spec.expectedBody, body, "body") ?? "?"})`;
  }
  return null;
}

/** A fetch for one attempt. Inspect `outcome` after Pi's stream has finished. */
export function makeRecorderFetch(spec: AttemptSpec, log: WireLog, env: NodeJS.ProcessEnv = process.env): { fetch: typeof fetch; outcome: AttemptOutcome } {
  const outcome: AttemptOutcome = {
    fetched: false,
    vetoed: null,
    integrity: null,
    networkError: null,
    status: null,
    headers: {},
    bodySha: null,
    raw: null,
    startedAt: 0,
    latencyMs: 0,
  };
  const base = { run_id: spec.runId, agent_id: spec.agentId, call_index: spec.callIndex, purpose: spec.purpose, attempt: spec.attempt };
  const dropped = droppedHeaderNames(env);
  const recorderFetch = async (input: string | URL | Request, init: RequestInit = {}): Promise<Response> => {
    if (outcome.fetched) throw new HistoryIntegrityError("a second HTTP request was made within one attempt");
    outcome.fetched = true;
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (typeof init.body !== "string") {
      outcome.integrity = new HistoryIntegrityError(`unexpected request body type ${typeof init.body}`);
      log.append({ ...base, phase: "integrity_violation", url, reason: outcome.integrity.message });
      throw outcome.integrity;
    }
    let body: Record<string, unknown>;
    let problem: string | null = null;
    try {
      body = JSON.parse(init.body) as Record<string, unknown>;
    } catch {
      outcome.integrity = new HistoryIntegrityError("request body is not JSON");
      throw outcome.integrity;
    }
    problem = integrityProblem(spec, body);
    const bodyText = spec.wireBody ?? init.body;
    if (!problem && spec.wireBody !== null) {
      // The bytes we send instead of the SDK's must carry the same request.
      try {
        if (canonicalJson(JSON.parse(spec.wireBody)) !== canonicalJson(body)) problem = "wire serialisation differs from the request";
      } catch {
        problem = "wire serialisation is not JSON";
      }
    }
    const sha = sha256Text(bodyText);
    outcome.bodySha = sha;
    if (!problem && spec.firstBodySha !== null && sha !== spec.firstBodySha) problem = "a retry is not byte-identical to the first attempt";
    if (problem) {
      outcome.integrity = new HistoryIntegrityError(`${spec.agentId} call ${spec.callIndex}: ${problem}`);
      log.append({ ...base, phase: "integrity_violation", url, request_sha256: sha, reason: problem });
      throw outcome.integrity;
    }
    try {
      spec.budget(body);
    } catch (e) {
      outcome.vetoed = e as Error;
      log.append({ ...base, phase: "vetoed", url, request_sha256: sha, reason: (e as Error).message });
      throw e;
    }
    const headers = new Headers(init.headers ?? {});
    for (const name of dropped) headers.delete(name);
    headers.delete("content-length"); // the body may have been re-serialised
    const loggedHeaders: Record<string, string> = {};
    const authPresent: string[] = [];
    headers.forEach((v, k) => {
      if (AUTH_HEADERS.has(k.toLowerCase())) authPresent.push(k.toLowerCase());
      else loggedHeaders[k] = v;
    });
    log.append({ ...base, phase: "sent", url, method: init.method ?? "POST", request_headers: loggedHeaders, credential_headers: authPresent, request_sha256: sha, request_body: bodyText });
    outcome.startedAt = performance.now();
    let res: Response;
    try {
      res = await fetch(input, { ...init, headers, body: bodyText });
    } catch (e) {
      outcome.networkError = e;
      outcome.latencyMs = performance.now() - outcome.startedAt;
      log.append({ ...base, phase: "network_error", url, error: String((e as Error)?.message ?? e) });
      throw e;
    }
    outcome.status = res.status;
    res.headers.forEach((v, k) => {
      outcome.headers[k.toLowerCase()] = v;
    });
    const respHeaders = { ...outcome.headers };
    for (const k of Object.keys(respHeaders)) if (AUTH_HEADERS.has(k) || k === "set-cookie") delete respHeaders[k];
    if (!res.body) {
      outcome.latencyMs = performance.now() - outcome.startedAt;
      outcome.raw = Promise.resolve("");
      log.append({ ...base, phase: "done", url, status: res.status, response_headers: respHeaders, response_body: "", latency_ms: outcome.latencyMs });
      return res;
    }
    const [forCaller, forLog] = res.body.tee();
    outcome.raw = (async () => {
      const chunks: Buffer[] = [];
      const reader = forLog.getReader();
      let readError: string | null = null;
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          chunks.push(Buffer.from(value));
        }
      } catch (e) {
        readError = String((e as Error)?.message ?? e);
      }
      const text = Buffer.concat(chunks).toString("utf8");
      outcome.latencyMs = performance.now() - outcome.startedAt;
      log.append({ ...base, phase: "done", url, status: res.status, response_headers: respHeaders, response_body: text, read_error: readError, latency_ms: outcome.latencyMs });
      if (readError !== null) outcome.networkError = new Error(`response body read failed: ${readError}`);
      return text;
    })();
    return new Response(forCaller, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
  return { fetch: recorderFetch as typeof fetch, outcome };
}
