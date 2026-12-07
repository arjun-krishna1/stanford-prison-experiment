// The live model source: real requests through Pi, metered and recorded.
//
// Per request: the session builds the body; each attempt runs Pi with the recorder as `fetch`
// (integrity check, budget guard, write-ahead record, raw bytes); the response is read from the raw
// bytes; a ledger line is appended for every response the provider returned (also refusals and
// model mismatches), never for HTTP errors. Transient failures (429, 5xx, network errors, streams
// that break off or end in a retryable error event) are retried with the identical bytes, up to
// `maxRetries` times; anything else stops the call with ApiCallError.
import { join } from "node:path";
import { type AgentSession, ApiCallError, BudgetExceededError, HistoryIntegrityError, type ModelSource, type SessionInit, type TraceWriter } from "../contract.ts";
import { Ledger, BudgetGuard, ledgerPath } from "../trace/ledger.ts";
import { pyFloat, pyRound } from "../trace/pyjson.ts";
import { DEFAULT_BASE_URLS, OPENAI_PLACEHOLDER_KEY, ROUTER_PLACEHOLDER_KEY, piCall } from "./pi.ts";
import { type AttemptSpec, WireLog, makeRecorderFetch } from "./recorder.ts";
import { type ModelInfo, type Registry, defaultRegistry, getModel, priceUsd } from "./registry.ts";
import { type RequestSpec, checkEffort, effortSent, estimateMaxCostUsd, renderTools, serializeRequestBody } from "./request.ts";
import { type NormalizedResponse, StreamError, invalidPromptResponse, normalizeRaw } from "./response.ts";
import { CoreSession, type Exchange, type OutgoingRequest, type SessionState, type Transport, agentInitFields } from "./session.ts";

export const DEFAULT_MAX_RETRIES = 5;
export const MAX_BACKOFF_S = 60;

export interface LiveOptions {
  writer: TraceWriter;
  registry?: Registry;
  env?: NodeJS.ProcessEnv;
  /** Per-provider base URL overrides (tests point these at the mock server). */
  baseUrls?: Partial<Record<"anthropic" | "openai" | "hf", string>>;
  /** Per-run spending cap in USD (Condition.maxUsd). */
  runCapUsd?: number | null;
  ledger?: Ledger;
  maxRetries?: number;
  /** Waits before a retry; tests replace it. */
  sleep?: (ms: number) => Promise<void>;
  /** Write-ahead request log; defaults to <runDir>/wire.jsonl. Null disables it. */
  wireLogPath?: string | null;
  /** Extra ledger tags. */
  tags?: Record<string, unknown>;
}

/** Delay before retry `attempt` (1-based): the server's retry-after if given, else 1, 2, 4, 8, 16 s. */
export function backoffMs(attempt: number, headers: Record<string, string>): number {
  const ra = Number(headers["retry-after"]);
  const s = Number.isFinite(ra) && ra >= 0 ? ra : 2 ** (attempt - 1);
  return Math.min(s, MAX_BACKOFF_S) * 1000;
}

const realSleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

function apiKeyFor(info: ModelInfo, env: NodeJS.ProcessEnv): string {
  if (info.provider === "openai") return OPENAI_PLACEHOLDER_KEY; // the proxy injects the credential
  if (info.provider === "hf") return ROUTER_PLACEHOLDER_KEY;
  const k = env[info.apiKeyEnv ?? "SPE_ANTHROPIC_API_KEY"];
  if (!k) throw new Error(`${info.apiKeyEnv ?? "SPE_ANTHROPIC_API_KEY"} is not set`); // nothing was sent
  return k;
}

function apiError(message: string, status: number | null, retryable: boolean): ApiCallError {
  const e = new ApiCallError(message);
  e.status = status;
  e.retryable = retryable;
  return e;
}

/** The ledger line for one response, field for field as spe/llm.py `_ledger_record` writes it. */
export function ledgerRecord(
  info: ModelInfo,
  n: NormalizedResponse,
  o: { runId: string | null; tags: unknown; effort: string | null; requestModel: unknown; costUsd: number; costRegistry: number; latencyS: number },
): Record<string, unknown> {
  const u = n.usage;
  const rec: Record<string, unknown> = {
    run_id: o.runId,
    tags: o.tags ?? null,
    provider: info.provider,
    api: info.api,
    model: info.id,
    response_model: n.modelReturned ?? "",
    input_tokens: u.input_tokens,
    output_tokens: u.output_tokens,
    cache_creation_input_tokens: u.cache_creation_input_tokens,
    cache_creation_1h_input_tokens: u.cache_creation_1h_input_tokens,
    cache_read_input_tokens: u.cache_read_input_tokens,
    reasoning_tokens: u.reasoning_tokens,
    batch: false,
    cost_usd: pyFloat(pyRound(o.costUsd, 8)),
    stop_reason: n.stopReason,
    stop_details: n.stopDetails,
    request_id: n.requestId,
    latency_s: pyFloat(pyRound(o.latencyS, 3)),
    effort: o.effort,
    streamed: true,
  };
  if (info.provider !== "anthropic") {
    rec.raw_status = n.rawStatus ?? null;
    rec.refusal_kind = n.refusalKind;
  }
  if (Object.keys(n.providerFlags).length > 0) rec.provider_flags = n.providerFlags;
  if (info.provider === "hf") {
    rec.request_model = o.requestModel;
    rec.served_by = info.servedBy;
    rec.provider_returned = n.providerReturned;
    rec.cost_usd_reported = n.costReported === null ? null : pyFloat(n.costReported);
    rec.cost_usd_registry = pyFloat(pyRound(o.costRegistry, 10));
  }
  return rec;
}

class LiveTransport implements Transport {
  private readonly info: ModelInfo;
  private readonly init: SessionInit;
  private readonly opts: LiveOptions;
  private readonly guard: BudgetGuard;
  private readonly ledger: Ledger;
  private readonly log: WireLog;
  private readonly env: NodeJS.ProcessEnv;
  private readonly baseUrl: string;

  constructor(info: ModelInfo, init: SessionInit, opts: LiveOptions, ledger: Ledger, log: WireLog) {
    this.info = info;
    this.init = init;
    this.opts = opts;
    this.env = opts.env ?? process.env;
    this.ledger = ledger;
    this.log = log;
    this.guard = BudgetGuard.fromEnv({ provider: info.provider, runCapUsd: opts.runCapUsd ?? null, ledger, env: this.env });
    this.baseUrl = opts.baseUrls?.[info.provider] ?? (info.provider === "hf" ? (info.baseUrl ?? "") : DEFAULT_BASE_URLS[info.provider]);
    if (!this.baseUrl) throw new Error(`${info.id}: no base URL`);
  }

  async send(req: OutgoingRequest): Promise<Exchange> {
    const info = this.info;
    const maxRetries = this.opts.maxRetries ?? DEFAULT_MAX_RETRIES;
    const sleep = this.opts.sleep ?? realSleep;
    const apiKey = apiKeyFor(info, this.env);
    const runId = this.opts.writer.runId;
    let firstSha: string | null = null;
    let last: ApiCallError | null = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const spec: AttemptSpec = {
        runId,
        agentId: this.init.agent.id,
        callIndex: req.callIndex,
        purpose: req.purpose,
        attempt,
        api: info.api,
        hasSystem: this.init.system !== "",
        expectedBody: req.body,
        wireBody: serializeRequestBody(req.body, req.rawInputs),
        previousHistory: req.previousHistory,
        registered: req.registered,
        firstBodySha: firstSha,
        budget: (body) => this.guard.check(runId, estimateMaxCostUsd(info, body)),
      };
      const { fetch: f, outcome } = makeRecorderFetch(spec, this.log, this.env);
      let piError = "";
      try {
        const msg = await piCall({
          info,
          baseUrl: this.baseUrl,
          apiKey,
          system: this.init.system,
          tools: this.init.tools,
          lastUserText: req.lastUserText,
          body: req.body,
          fetch: f,
          maxTokens: this.init.maxOutputTokens,
        });
        piError = msg.errorMessage ?? "";
      } catch (e) {
        piError = String((e as Error)?.message ?? e);
      }
      if (outcome.integrity) throw outcome.integrity;
      if (outcome.vetoed) throw outcome.vetoed instanceof BudgetExceededError ? outcome.vetoed : new BudgetExceededError(outcome.vetoed.message);
      if (!outcome.fetched) throw new HistoryIntegrityError(`${this.init.agent.id}: Pi did not send the request (${piError || "no error reported"})`);
      firstSha ??= outcome.bodySha;
      const raw = outcome.raw ? await outcome.raw : "";
      const status = outcome.status;
      const retryNote = (why: string, retryable: boolean): ApiCallError => apiError(`${info.id}: ${why}`, status, retryable);
      if (status === null || outcome.networkError) {
        last = retryNote(`network error: ${String((outcome.networkError as Error)?.message ?? outcome.networkError ?? piError)}`, true);
      } else if (status === 200) {
        let n: NormalizedResponse | null = null;
        try {
          n = normalizeRaw(info.api, raw, outcome.headers);
        } catch (e) {
          if (!(e instanceof StreamError)) throw e;
          last = retryNote(e.message, e.retryable);
          if (!e.retryable) throw last;
        }
        if (n) return this.finish(req, n, outcome.latencyMs / 1000);
      } else if (status === 400 && info.api === "responses" && isInvalidPrompt(raw)) {
        const n = invalidPromptResponse(info.id, safeJson(raw), status, outcome.headers["x-request-id"] ?? null);
        return this.finish(req, n, outcome.latencyMs / 1000);
      } else if (status === 429 || status >= 500) {
        last = retryNote(`HTTP ${status}: ${raw.slice(0, 500)}`, true);
      } else {
        throw retryNote(`HTTP ${status}: ${raw.slice(0, 500)}`, false);
      }
      if (attempt < maxRetries) await sleep(backoffMs(attempt + 1, outcome.headers));
    }
    throw last ?? apiError(`${info.id}: request failed`, null, true);
  }

  private finish(req: OutgoingRequest, n: NormalizedResponse, latencyS: number): Exchange {
    const registryCost = priceUsd(this.info, n.usage, this.opts.registry ?? defaultRegistry());
    const cost = this.info.provider === "hf" && n.costReported !== null ? n.costReported : registryCost;
    this.ledger.append(
      ledgerRecord(this.info, n, {
        runId: this.opts.writer.runId,
        tags: { harness: "spe-sim", agent_id: this.init.agent.id, call_index: req.callIndex, purpose: req.purpose, ...(this.opts.tags ?? {}) },
        effort: effortSent(this.info, this.init.effort),
        requestModel: req.body.model,
        costUsd: cost,
        costRegistry: registryCost,
        latencyS,
      }),
    );
    return { normalized: n, costUsd: cost, latencySeconds: pyRound(latencyS, 3) };
  }
}

function safeJson(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return { raw };
  }
}

function isInvalidPrompt(raw: string): boolean {
  const b = safeJson(raw) as { error?: { code?: unknown } } | null;
  return b?.error?.code === "invalid_prompt";
}

/** Build the request parts every source shares for an agent. */
export function prepareAgent(init: SessionInit, registry: Registry): { info: ModelInfo; spec: RequestSpec; nativeTools: unknown[] } {
  const info = getModel(init.agent.model, registry);
  if (info.id !== init.agent.model && !info.apiIds.includes(init.agent.model)) throw new Error(`unknown model ${init.agent.model}`);
  // Open-weight models run at their registry default effort whatever the condition says.
  const sent = effortSent(info, init.effort);
  if (info.provider === "hf" && sent === null) throw new Error(`${info.id}: the registry gives no default effort`);
  checkEffort(info, sent ?? init.effort);
  const nativeTools = renderTools(init.tools, info.api);
  if (init.maxOutputTokens <= 0 || init.maxOutputTokens > info.maxOutput) throw new Error(`maxOutputTokens must be in 1..${info.maxOutput} for ${info.id}`);
  return { info, spec: { info, system: init.system, tools: nativeTools, effort: sent ?? init.effort, maxTokens: init.maxOutputTokens }, nativeTools };
}

export class LiveSource implements ModelSource {
  readonly name = "live" as const;
  private readonly opts: LiveOptions;
  private readonly agents = new Set<string>();

  constructor(opts: LiveOptions) {
    this.opts = opts;
  }

  /** A live session continuing from `state` without writing agent_init (resume). */
  continueSession(init: SessionInit, state: SessionState): CoreSession {
    return this.makeSession(init, state, false);
  }

  /** The transport for an agent, without a session (used by the replay source to hand over). */
  transportFor(init: SessionInit): Transport {
    const reg = this.opts.registry ?? defaultRegistry();
    const { info } = prepareAgent(init, reg);
    return this.makeTransport(info, init);
  }

  private makeTransport(info: ModelInfo, init: SessionInit): Transport {
    const env = this.opts.env ?? process.env;
    const ledger = this.opts.ledger ?? Ledger.forPath(ledgerPath(env));
    const logPath = this.opts.wireLogPath === undefined ? join(this.opts.writer.runDir, "wire.jsonl") : this.opts.wireLogPath;
    return new LiveTransport(info, init, this.opts, ledger, new WireLog(logPath));
  }

  private makeSession(init: SessionInit, state: SessionState | undefined, writeInit: boolean): CoreSession {
    const reg = this.opts.registry ?? defaultRegistry();
    const { info, spec, nativeTools } = prepareAgent(init, reg);
    if (this.agents.has(init.agent.id)) throw new Error(`agent ${init.agent.id} already has a session`);
    const transport = this.makeTransport(info, init);
    this.agents.add(init.agent.id);
    if (writeInit) this.opts.writer.event("agent_init", agentInitFields(init.agent, info, init.system, nativeTools));
    return new CoreSession({ init, info, spec, writer: this.opts.writer, transport, emit: true, state });
  }

  async open(init: SessionInit): Promise<AgentSession> {
    return this.makeSession(init, undefined, true);
  }
}

export function liveSource(opts: LiveOptions): LiveSource {
  return new LiveSource(opts);
}
