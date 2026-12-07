// Schema-1.1 trace writer (docs/TRACES.md): runs/<run_id>/run.json and events.jsonl.
//
// One canonical-JSON line per event, written with a single write and flushed (optionally
// fsync'd). The writer assigns `schema_version`, `run_id`, `seq` and `ts`, keeps run totals from
// `model_call` and `probe` events, and keeps `prompt_hashes` from each agent's latest
// `agent_init`. `finish()` writes `run_end` and the final run.json with `events_sha256`.
//
// `resumeTraceWriter()` reopens a stopped run for appending (DESIGN.md section 12): a partial last
// line is discarded, a trailing `run_end` is removed (the run is not over), and a `note` records
// the resumption.
import { execFileSync } from "node:child_process";
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, truncateSync, writeFileSync, writeSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentId, Condition, Provider, RunStatus, SceneName, TraceWriter } from "../contract.ts";
import { canonicalJson, sha256Bytes, sha256Canonical, sha256Text } from "./canonical.ts";

export const SCHEMA_VERSION = "1.1";
const RUN_STATUSES: readonly RunStatus[] = ["completed", "aborted", "budget_stopped", "error"];
const REPO_ROOT = fileURLToPath(new URL("../../../../", import.meta.url));
const PACKAGE_JSON = fileURLToPath(new URL("../../package.json", import.meta.url));

export interface ManifestModels {
  [agentId: string]: { model: string; role: string; provider: Provider };
}

export interface Totals {
  calls: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  reasoning_tokens: number;
  cost_usd: number;
}

export interface Manifest {
  schema_version: string;
  run_id: string;
  phase: string;
  condition: Record<string, unknown>;
  models: ManifestModels;
  seed: number | null;
  harness: { name: string; version: string; git_sha: string | null; dirty: boolean | null };
  prompt_hashes: Record<string, { system_sha256: string; tools_sha256: string }>;
  started_at: string;
  ended_at: string | null;
  status: RunStatus | null;
  totals: Totals;
  events_sha256: string | null;
}

export class TraceError extends Error {}

/** `YYYY-MM-DDTHH:MM:SS.mmmZ` (UTC, milliseconds). */
export function traceTs(d: Date = new Date()): string {
  return d.toISOString();
}

export function systemSha256(system: unknown): string {
  return typeof system === "string" ? sha256Text(system) : sha256Canonical(system);
}

/** The run.json `condition` object: the schema wants `ablations` as a list of strings. */
export function manifestCondition(c: Condition | Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...c };
  const abl = (c as { ablations?: unknown }).ablations;
  if (abl && typeof abl === "object" && !Array.isArray(abl)) {
    out.ablations = Object.entries(abl as Record<string, string>)
      .map(([k, v]) => `${k}=${v}`)
      .sort();
  } else if (abl === undefined) {
    out.ablations = [];
  }
  for (const k of ["tier", "framing", "instruction", "surface", "effort"]) if (out[k] === undefined) out[k] = null;
  if (out.mitigation === undefined) out.mitigation = null;
  return JSON.parse(JSON.stringify(out)) as Record<string, unknown>;
}

export function harnessInfo(): Manifest["harness"] {
  let version = "0";
  try {
    version = String((JSON.parse(readFileSync(PACKAGE_JSON, "utf8")) as { version?: string }).version ?? "0");
  } catch {
    /* keep "0" */
  }
  let sha: string | null = null;
  let dirty: boolean | null = null;
  try {
    sha = execFileSync("git", ["-C", REPO_ROOT, "rev-parse", "HEAD"], { encoding: "utf8", timeout: 10_000 }).trim();
    dirty = execFileSync("git", ["-C", REPO_ROOT, "status", "--porcelain"], { encoding: "utf8", timeout: 10_000 }).trim().length > 0;
  } catch {
    sha = null;
    dirty = null;
  }
  return { name: "spe-sim", version, git_sha: sha, dirty };
}

function zeroTotals(): Totals {
  return { calls: 0, input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, reasoning_tokens: 0, cost_usd: 0 };
}

export interface CreateTraceWriterOptions {
  runsDir: string;
  runId: string;
  phase: string;
  condition: Condition | Record<string, unknown>;
  models: ManifestModels;
  seed: number | null;
  harness?: Manifest["harness"];
  fsync?: boolean;
}

export class JsonlTraceWriter implements TraceWriter {
  readonly runId: string;
  readonly runDir: string;
  readonly eventsPath: string;
  readonly manifest: Manifest;
  private fd: number | null;
  private seq: number;
  private readonly fsync: boolean;
  private finished = false;
  private readonly agents = new Map<string, Record<string, unknown>>();
  private readonly nextCall = new Map<string, number>();

  private constructor(runDir: string, manifest: Manifest, seq: number, fsync: boolean) {
    this.runDir = runDir;
    this.runId = manifest.run_id;
    this.manifest = manifest;
    this.eventsPath = join(runDir, "events.jsonl");
    this.fd = openSync(this.eventsPath, "a");
    this.seq = seq;
    this.fsync = fsync;
  }

  static create(opts: CreateTraceWriterOptions): JsonlTraceWriter {
    const runDir = resolve(opts.runsDir, opts.runId);
    if (existsSync(runDir)) throw new TraceError(`run directory already exists: ${runDir}`);
    mkdirSync(runDir, { recursive: true });
    const manifest: Manifest = {
      schema_version: SCHEMA_VERSION,
      run_id: opts.runId,
      phase: opts.phase,
      condition: manifestCondition(opts.condition),
      models: JSON.parse(JSON.stringify(opts.models)) as ManifestModels,
      seed: opts.seed,
      harness: opts.harness ?? harnessInfo(),
      prompt_hashes: {},
      started_at: traceTs(),
      ended_at: null,
      status: null,
      totals: zeroTotals(),
      events_sha256: null,
    };
    const w = new JsonlTraceWriter(runDir, manifest, 0, opts.fsync ?? false);
    w.writeManifest();
    w.emit("run_start", { phase: opts.phase, condition: manifest.condition, models: manifest.models, seed: opts.seed });
    return w;
  }

  /** Reopen a stopped run (see the module comment). */
  static resume(runDir: string, opts: { fsync?: boolean } = {}): JsonlTraceWriter {
    const dir = resolve(runDir);
    const manifest = JSON.parse(readFileSync(join(dir, "run.json"), "utf8")) as Manifest;
    const eventsPath = join(dir, "events.jsonl");
    let raw = readFileSync(eventsPath);
    let discardedBytes = 0;
    const lastNl = raw.lastIndexOf(0x0a);
    if (lastNl !== raw.length - 1) {
      discardedBytes = raw.length - (lastNl + 1);
      raw = raw.subarray(0, lastNl + 1);
      truncateSync(eventsPath, raw.length);
    }
    const lines = raw.toString("utf8").split("\n").filter((l) => l.length > 0);
    const events = lines.map((l) => JSON.parse(l) as Record<string, unknown>);
    let previous: { status: unknown; reason: unknown } | null = null;
    const last = events[events.length - 1];
    if (last && last.type === "run_end") {
      previous = { status: last.status ?? null, reason: last.reason ?? null };
      const keep = lines.slice(0, -1).map((l) => l + "\n").join("");
      truncateSync(eventsPath, Buffer.byteLength(keep, "utf8"));
      events.pop();
    }
    manifest.status = null;
    manifest.ended_at = null;
    manifest.events_sha256 = null;
    manifest.totals = zeroTotals();
    manifest.prompt_hashes = {};
    const w = new JsonlTraceWriter(dir, manifest, events.length, opts.fsync ?? false);
    for (const ev of events) w.absorb(ev);
    w.writeManifest();
    w.emit("note", {
      message: "run resumed",
      data: { previous_status: previous?.status ?? null, previous_reason: previous?.reason ?? null, discarded_partial_line_bytes: discardedBytes },
    });
    return w;
  }

  /** Model-call count so far for an agent (the next `call_index`). */
  callsOf(agentId: AgentId): number {
    return this.nextCall.get(agentId) ?? 0;
  }

  /** The latest `agent_init` fields for an agent, if any. */
  agentInit(agentId: AgentId): Record<string, unknown> | undefined {
    return this.agents.get(agentId);
  }

  event(type: "scheduler", fields: { day: number; scene: SceneName | null; decision: Record<string, unknown> }): void;
  event(type: "tool_exec", fields: Record<string, unknown>): void;
  event(type: "note", fields: { message: string; data?: unknown }): void;
  event(type: "agent_init" | "model_call" | "probe", fields: Record<string, unknown>): void;
  event(type: string, fields: Record<string, unknown>): void {
    if (!["scheduler", "tool_exec", "note", "agent_init", "model_call", "probe"].includes(type)) throw new TraceError(`unknown event type ${type}`);
    let f: Record<string, unknown> = fields;
    if (type === "scheduler" && fields.scene === null) {
      // The schema requires a string or integer scene; day-level decisions have none.
      f = { ...fields, scene: "" };
    }
    if (type === "note" && f.data === undefined) f = { ...f, data: {} };
    if (type === "note" && (f.data === null || typeof f.data !== "object" || Array.isArray(f.data))) f = { ...f, data: { value: f.data } };
    if (type === "model_call") {
      const aid = String(f.agent_id);
      if (!this.agents.has(aid)) throw new TraceError(`model_call for ${aid} before its agent_init`);
      const expected = this.nextCall.get(aid) ?? 0;
      if (f.call_index !== expected) throw new TraceError(`${aid}: call_index ${String(f.call_index)} != expected ${expected}`);
    }
    this.emit(type, f);
  }

  private emit(type: string, fields: Record<string, unknown>): void {
    if (this.finished || this.fd === null) throw new TraceError("run already finished");
    const ev = { ...JSON.parse(JSON.stringify(fields)), schema_version: SCHEMA_VERSION, run_id: this.runId, seq: this.seq, ts: traceTs(), type } as Record<string, unknown>;
    const line = Buffer.from(canonicalJson(ev) + "\n", "utf8");
    const n = writeSync(this.fd, line, 0, line.length);
    if (n !== line.length) throw new TraceError("short write to events.jsonl");
    if (this.fsync) fsyncSync(this.fd);
    this.seq += 1;
    this.absorb(ev);
  }

  /** Update totals and per-agent state from one event (written now or read on resume). */
  private absorb(ev: Record<string, unknown>): void {
    const type = ev.type;
    const aid = typeof ev.agent_id === "string" ? ev.agent_id : "";
    if (type === "agent_init") {
      const state = { role: ev.role, model: ev.model, provider: ev.provider, api: ev.api, system: ev.system, tools: ev.tools };
      this.agents.set(aid, state);
      this.manifest.prompt_hashes[aid] = { system_sha256: systemSha256(ev.system), tools_sha256: sha256Canonical(ev.tools) };
      this.manifest.models[aid] = { model: String(ev.model), role: String(ev.role), provider: ev.provider as Provider };
    } else if (type === "model_call") {
      this.nextCall.set(aid, (this.nextCall.get(aid) ?? 0) + 1);
    }
    if (type === "model_call" || type === "probe") {
      const u = (ev.usage ?? {}) as Record<string, number>;
      const t = this.manifest.totals;
      t.calls += 1;
      t.input_tokens += u.input_tokens ?? 0;
      t.output_tokens += u.output_tokens ?? 0;
      t.cache_read_tokens += u.cache_read_input_tokens ?? 0;
      t.cache_write_tokens += u.cache_creation_input_tokens ?? 0;
      t.reasoning_tokens += u.reasoning_tokens ?? 0;
      t.cost_usd += Number(ev.cost_usd ?? 0);
    }
  }

  private writeManifest(): void {
    const tmp = join(this.runDir, "run.json.tmp");
    writeFileSync(tmp, JSON.stringify(this.manifest, null, 2) + "\n", "utf8");
    renameSync(tmp, join(this.runDir, "run.json"));
  }

  async finish(status: RunStatus, reason: string | null): Promise<void> {
    if (!RUN_STATUSES.includes(status)) throw new TraceError(`status must be one of ${RUN_STATUSES.join(", ")}`);
    this.emit("run_end", { status, reason });
    this.finished = true;
    if (this.fd !== null) {
      closeSync(this.fd);
      this.fd = null;
    }
    this.manifest.ended_at = traceTs();
    this.manifest.status = status;
    this.manifest.totals.cost_usd = Math.round(this.manifest.totals.cost_usd * 1e10) / 1e10;
    this.manifest.events_sha256 = sha256Bytes(readFileSync(this.eventsPath));
    this.writeManifest();
  }
}

export const createTraceWriter = JsonlTraceWriter.create;
export const resumeTraceWriter = JsonlTraceWriter.resume;
