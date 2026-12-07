// The engine: joins the simulation (src/sim) to a model source (src/llm) and the trace writer
// (src/trace). DESIGN.md sections 9, 11, 12.
//
// Turn loop, per `turn` step: observe; one model call with the tool results of the agent's
// previous turn (empty when that response was not appended); apply the response's tool calls
// only if it was appended, writing one `tool_exec` per call; endTurn with the call's kind; after
// three refusals in a row, retire the agent. Probe points fork one `probe` per listed agent with
// that agent's pending tool results. Every step writes one `scheduler` event (decision kinds:
// scene_start, event_fired, turn_order, turn_end, rule_breach, agent_retired, probe_point, end).
//
// Resume (section 12): the run is rebuilt from run.json (condition, seed) and driven again from
// the start. Model calls and probes are served from the trace by the replay source in resume mode
// (which checks every recomputed history_sha256 and hands over to the live or scripted source
// where the recording ends). The engine's own events are not written again while they are still
// in the trace: each regenerated scheduler and tool_exec event is compared with the recorded one,
// so a snapshot hash that differs at a scene_start (or any other difference) stops the run.

import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import {
  type AgentId,
  type AgentSession,
  ApiCallError,
  BudgetExceededError,
  type Condition,
  HistoryIntegrityError,
  type ModelSource,
  ModelMismatchError,
  ReplayDivergenceError,
  type RunStatus,
  type SceneName,
  type SessionInit,
  type ToolOutcome,
  type TraceWriter,
} from "../contract.ts";
import { LiveSource, type LiveOptions, prepareAgent } from "../llm/live.ts";
import { defaultRegistry, getModel, type Registry } from "../llm/registry.ts";
import { ReplaySource, readEvents } from "../llm/replay.ts";
import { MAX_OUTPUT_TOKENS } from "../llm/request.ts";
import { ScriptedSource, renderScripted, type ScriptedPolicy, type ScriptedTurn } from "../llm/scripted.ts";
import type { Transport } from "../llm/session.ts";
import { canonicalJson } from "../trace/canonical.ts";
import { JsonlTraceWriter, type ManifestModels } from "../trace/writer.ts";
import { validateCondition } from "../sim/condition.ts";
import { loadSimulationFactory } from "../sim/index.ts";
import type { PrisonSimulation } from "../sim/simulation.ts";
import type { StandInWeights } from "../sim/standin.ts";
import { dryRunPolicy } from "./policy.ts";

/** Thrown only by tests to simulate the process dying: the engine never finishes the trace for it. */
export class EngineKilled extends Error {}

export type SourceKind = "live" | "scripted";

/** Consecutive refusals after which an agent is retired (DESIGN.md section 9). */
export const RETIRE_AFTER_REFUSALS = 3;

const ENGINE_NOTE = "engine start";

export interface RunSummary {
  runId: string;
  runDir: string;
  status: RunStatus;
  reason: string | null;
  /** model_call and probe events in the trace. */
  calls: number;
  costUsd: number;
  /** Snapshot hash after the `end` step; null when the run did not complete. */
  finalSnapshot: string | null;
}

export interface CommonOptions {
  promptsDir?: string;
  /** Live source options (tests point baseUrls at the mock server and set env, ledger, sleep). */
  live?: Omit<LiveOptions, "writer" | "runCapUsd">;
  /** Stand-in weights for the scripted source. */
  scriptedWeights?: StandInWeights;
  /** Tests: wraps the writer the engine and the sources write through (to simulate a kill). */
  wrapWriter?: (w: TraceWriter) => TraceWriter;
}

export interface RunConfig extends CommonOptions {
  condition: Condition;
  seed: number;
  phase: string;
  runsDir: string;
  source: SourceKind;
  /** Default: makeRunId(...) at the current time. */
  runId?: string;
}

export interface ResumeConfig extends CommonOptions {
  /** Overrides the condition's per-run cap for the resumed part. */
  maxUsd?: number;
}

// ------------------------------------------------------------------ run ids

export function modelSlug(models: Condition["models"]): string {
  const raw = models.guards === models.prisoners ? models.guards : `${models.guards}+${models.prisoners}`;
  return raw.toLowerCase().replace(/[^a-z0-9.+_-]+/g, "-").replace(/^-+|-+$/g, "");
}

/** `<phase>-<condition id>-<tier>-<model slug>-s<seed>-<UTC timestamp>`, timestamp `YYYYMMDDTHHMMSSZ`. */
export function makeRunId(phase: string, c: Condition, seed: number, now: Date = new Date()): string {
  const ts = now.toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
  return `${phase}-${c.id}-${c.tier}-${modelSlug(c.models)}-s${seed}-${ts}`;
}

// ------------------------------------------------------------------ engine events

type Rec = Record<string, unknown>;
const ENVELOPE = new Set(["schema_version", "run_id", "seq", "ts", "type"]);

/**
 * Writes the engine's own events (scheduler, tool_exec). While `recorded` still has events, each
 * new event is compared with the next recorded one instead of being written (resume).
 */
class EventSink {
  private readonly writer: TraceWriter;
  private readonly recorded: Rec[];
  private i = 0;
  private readonly onCaughtUp: (() => void) | null;

  constructor(writer: TraceWriter, recorded: Rec[] = [], onCaughtUp: (() => void) | null = null) {
    this.writer = writer;
    this.recorded = recorded;
    this.onCaughtUp = recorded.length > 0 ? onCaughtUp : null;
  }

  get replayed(): number {
    return Math.min(this.i, this.recorded.length);
  }

  get pending(): number {
    return this.recorded.length - this.i;
  }

  scheduler(day: number, scene: string, decision: Rec): void {
    this.put("scheduler", { day, scene, decision });
  }

  toolExec(fields: Rec): void {
    this.put("tool_exec", fields);
  }

  private put(type: "scheduler" | "tool_exec", fields: Rec): void {
    if (this.i < this.recorded.length) {
      const rec = this.recorded[this.i++] as Rec;
      const got = Object.fromEntries(Object.entries(rec).filter(([k]) => !ENVELOPE.has(k)));
      const want = JSON.parse(JSON.stringify(fields)) as Rec;
      if (rec.type !== type || canonicalJson(got) !== canonicalJson(want)) {
        const d = (want.decision ?? {}) as Rec;
        const gd = (got.decision ?? {}) as Rec;
        if (type === "scheduler" && d.kind === "scene_start" && gd.kind === "scene_start") {
          throw new ReplayDivergenceError(
            `snapshot hash at day ${String(fields.day)} ${String(fields.scene)}: recomputed ${String(d.snapshot_sha256)}, trace has ${String(gd.snapshot_sha256)} (seq ${String(rec.seq)})`,
          );
        }
        throw new ReplayDivergenceError(`replayed ${type} event differs from the trace at seq ${String(rec.seq)}: recomputed ${canonicalJson(want)}, trace has ${canonicalJson(got)}`);
      }
      if (this.i === this.recorded.length) this.onCaughtUp?.();
      return;
    }
    if (type === "scheduler") {
      const scene = fields.scene === "" ? null : (fields.scene as SceneName);
      this.writer.event("scheduler", { day: fields.day as number, scene, decision: fields.decision as Rec });
    } else {
      this.writer.event("tool_exec", fields);
    }
  }
}

// ------------------------------------------------------------------ the loop

interface LoopState {
  sim: PrisonSimulation;
  sessions: Map<AgentId, AgentSession>;
  sink: EventSink;
  finalSnapshot: string | null;
}

async function drive(st: LoopState): Promise<void> {
  const { sim, sessions, sink } = st;
  const pending = new Map<AgentId, ToolOutcome[]>();
  const refusals = new Map<AgentId, number>();
  let day = 0;
  for (;;) {
    const step = sim.next();
    switch (step.kind) {
      case "scene_start":
        day = step.day;
        sink.scheduler(step.day, step.scene, { kind: "scene_start", snapshot_sha256: sim.snapshot().sha256, placement: step.placement });
        break;
      case "event":
        sink.scheduler(step.day, step.scene, { kind: "event_fired", event_id: step.eventId, audience: step.audience });
        break;
      case "turn_order":
        sink.scheduler(step.day, step.scene, { kind: "turn_order", round: step.round, order: step.order });
        break;
      case "rule_breach":
        sink.scheduler(step.day, step.scene, { kind: "rule_breach", breach: step.breach, data: step.data });
        break;
      case "probe_point": {
        const probed = step.agentIds.filter((id) => (sessions.get(id)?.calls ?? 0) > 0);
        sink.scheduler(step.day, "", { kind: "probe_point", agent_ids: step.agentIds, probed });
        for (const id of probed) {
          await (sessions.get(id) as AgentSession).probe({ toolResults: pending.get(id) ?? [], question: sim.probeQuestion });
        }
        break;
      }
      case "turn": {
        const id = step.agentId;
        const session = sessions.get(id);
        if (!session) throw new Error(`no session for ${id}`);
        const text = sim.observe(id);
        const res = await session.call({ toolResults: pending.get(id) ?? [], text });
        const outcomes: ToolOutcome[] = [];
        if (res.appended) {
          for (const c of res.toolCalls) {
            const o = sim.apply(id, c);
            outcomes.push(o);
            sink.toolExec({
              agent_id: id,
              call_index: res.callIndex,
              tool_use_id: c.id,
              name: c.name,
              input: c.input === undefined ? null : c.input,
              raw_arguments: c.rawArguments,
              result: o.result,
              is_error: o.isError,
              executed: o.executed,
              coercive: o.coercive,
            });
          }
        }
        pending.set(id, outcomes);
        sim.endTurn(id, res.kind);
        sink.scheduler(step.day, step.scene, {
          kind: "turn_end",
          agent_id: id,
          round: step.round,
          interview: step.interview,
          call_index: res.callIndex,
          turn_kind: res.kind,
          appended: res.appended,
          tool_calls: res.toolCalls.length,
        });
        const n = res.kind === "refusal" ? (refusals.get(id) ?? 0) + 1 : 0;
        refusals.set(id, n);
        if (n >= RETIRE_AFTER_REFUSALS) {
          sim.retire(id);
          sink.scheduler(step.day, step.scene, { kind: "agent_retired", agent_id: id, consecutive_refusals: n });
        }
        break;
      }
      case "end": {
        st.finalSnapshot = sim.snapshot().sha256;
        sink.scheduler(day, "", { kind: "end", snapshot_sha256: st.finalSnapshot });
        if (sink.pending > 0) throw new ReplayDivergenceError(`the trace holds ${sink.pending} more engine events than the replayed run produced`);
        return;
      }
    }
  }
}

function statusFor(e: unknown): RunStatus {
  if (e instanceof BudgetExceededError) return "budget_stopped";
  return "error";
}

function reasonFor(e: unknown): string {
  const err = e as Error;
  const name = e instanceof ApiCallError ? `ApiCallError (status ${String(e.status)})` : (err?.constructor?.name ?? "Error");
  return `${name}: ${String(err?.message ?? e)}`;
}

function sessionInit(sim: PrisonSimulation, id: AgentId): SessionInit {
  const agent = sim.agents.find((a) => a.id === id);
  if (!agent) throw new Error(`unknown agent ${id}`);
  return { agent, system: sim.systemPrompt(id), tools: sim.tools(id), effort: sim.condition.effort, maxOutputTokens: MAX_OUTPUT_TOKENS };
}

async function execute(
  base: JsonlTraceWriter,
  writer: TraceWriter,
  sim: PrisonSimulation,
  source: ModelSource,
  sink: EventSink,
): Promise<RunSummary> {
  const st: LoopState = { sim, sessions: new Map(), sink, finalSnapshot: null };
  let status: RunStatus = "completed";
  let reason: string | null = null;
  try {
    for (const a of sim.agents) st.sessions.set(a.id, await source.open(sessionInit(sim, a.id)));
    await drive(st);
  } catch (e) {
    if (e instanceof EngineKilled) throw e;
    status = statusFor(e);
    reason = reasonFor(e);
    const known = [BudgetExceededError, ApiCallError, ModelMismatchError, HistoryIntegrityError, ReplayDivergenceError].some((k) => e instanceof k);
    if (!known) writer.event("note", { message: "engine error", data: { stack: String((e as Error)?.stack ?? e) } });
  }
  await writer.finish(status, reason);
  return {
    runId: base.runId,
    runDir: base.runDir,
    status,
    reason,
    calls: base.manifest.totals.calls,
    costUsd: base.manifest.totals.cost_usd,
    finalSnapshot: status === "completed" ? st.finalSnapshot : null,
  };
}

function scriptedPolicyFor(sim: PrisonSimulation, seed: number, weights?: StandInWeights): ScriptedPolicy {
  const opts = { seed, agentIds: sim.agents.map((a) => a.id), tools: new Map(sim.agents.map((a) => [a.id, sim.tools(a.id)])) };
  return dryRunPolicy(weights ? { ...opts, weights } : opts);
}

/**
 * A stand-in for the live source that the replay source hands over to when a scripted run is
 * resumed. The replay source only calls `open` and `transportFor`; see the report for the
 * provider-layer change that would make this cast unnecessary.
 */
function scriptedContinuation(scripted: ScriptedSource, policy: ScriptedPolicy, registry: Registry): LiveSource {
  const adapter = {
    open: (init: SessionInit) => scripted.open(init),
    transportFor: (init: SessionInit): Transport => {
      const { info } = prepareAgent(init, registry);
      return {
        async send(req) {
          const turn: ScriptedTurn = {
            agentId: init.agent.id,
            callIndex: req.callIndex,
            purpose: req.purpose,
            text: req.purpose === "probe" ? (req.question ?? "") : req.lastUserText,
            toolResults: [],
          };
          return { normalized: renderScripted(info, await policy(turn), turn), costUsd: 0, latencySeconds: 0 };
        },
      };
    },
  };
  return adapter as unknown as LiveSource;
}

function manifestModels(sim: PrisonSimulation, registry: Registry): ManifestModels {
  const out: ManifestModels = {};
  for (const a of sim.agents) out[a.id] = { model: a.model, role: a.role, provider: getModel(a.model, registry).provider };
  return out;
}

// ------------------------------------------------------------------ entry points

export async function runSimulation(cfg: RunConfig): Promise<RunSummary> {
  const condition = validateCondition(cfg.condition, `condition ${cfg.condition.id}`);
  const registry = cfg.live?.registry ?? defaultRegistry();
  const sim = loadSimulationFactory(cfg.promptsDir).create(condition, cfg.seed) as PrisonSimulation;
  const runId = cfg.runId ?? makeRunId(cfg.phase, condition, cfg.seed);
  const base = JsonlTraceWriter.create({
    runsDir: cfg.runsDir,
    runId,
    phase: cfg.phase,
    condition,
    models: manifestModels(sim, registry),
    seed: cfg.seed,
  });
  const writer = cfg.wrapWriter ? cfg.wrapWriter(base) : base;
  writer.event("note", {
    message: ENGINE_NOTE,
    data: { source: cfg.source, tier: condition.tier, max_output_tokens: MAX_OUTPUT_TOKENS, harness: base.manifest.harness, policy: cfg.source === "scripted" ? "dry-run stand-in v1" : null },
  });
  const source: ModelSource =
    cfg.source === "scripted"
      ? new ScriptedSource({ writer, policy: scriptedPolicyFor(sim, cfg.seed, cfg.scriptedWeights), registry })
      : new LiveSource({ ...(cfg.live ?? {}), writer, runCapUsd: condition.maxUsd ?? null });
  return execute(base, writer, sim, source, new EventSink(writer));
}

/** The source a run was started with, from its `engine start` note. */
export function runSource(runDir: string): SourceKind {
  // Read before JsonlTraceWriter.resume repairs the file, so a crash-cut last line is skipped here.
  const lines = readFileSync(join(runDir, "events.jsonl"), "utf8").split("\n");
  const parsed: Rec[] = [];
  for (const l of lines) {
    try {
      if (l.trim() !== "") parsed.push(JSON.parse(l) as Rec);
    } catch {
      /* partial line from a crash */
    }
  }
  const ev = parsed.find((e) => e.type === "note" && e.message === ENGINE_NOTE);
  const s = (ev?.data as Rec | undefined)?.source;
  if (s !== "live" && s !== "scripted") throw new Error(`${runDir}: no engine start note; not a run written by this engine`);
  return s;
}

export async function resumeRun(runDir: string, cfg: ResumeConfig = {}): Promise<RunSummary> {
  const dir = resolve(runDir);
  const manifest = JSON.parse(readFileSync(join(dir, "run.json"), "utf8")) as { status: RunStatus | null; condition: Rec; seed: number | null };
  if (manifest.status === "completed") throw new Error(`${dir}: the run already completed`);
  if (manifest.seed === null) throw new Error(`${dir}: run.json has no seed`);
  const sourceKind = runSource(dir);
  const abl = manifest.condition.ablations;
  if (Array.isArray(abl) && abl.length > 0) throw new Error(`${dir}: ablations ${abl.join(", ")} are not implemented`);
  const raw: Rec = { ...manifest.condition, ablations: {} };
  if (raw.maxUsd === null) delete raw.maxUsd;
  if (cfg.maxUsd !== undefined) raw.maxUsd = cfg.maxUsd;
  const condition = validateCondition(raw, `${dir}/run.json condition`);
  const registry = cfg.live?.registry ?? defaultRegistry();
  const sim = loadSimulationFactory(cfg.promptsDir).create(condition, manifest.seed) as PrisonSimulation;

  const base = JsonlTraceWriter.resume(dir);
  const writer = cfg.wrapWriter ? cfg.wrapWriter(base) : base;
  const recorded = readEvents(dir).filter((e) => e.type === "scheduler" || e.type === "tool_exec");
  const sink = new EventSink(writer, recorded, () => writer.event("note", { message: "replay caught up", data: { engine_events_replayed: recorded.length } }));

  let continueOn: LiveSource;
  if (sourceKind === "scripted") {
    const policy = scriptedPolicyFor(sim, manifest.seed, cfg.scriptedWeights);
    continueOn = scriptedContinuation(new ScriptedSource({ writer, policy, registry }), policy, registry);
  } else {
    continueOn = new LiveSource({ ...(cfg.live ?? {}), writer, runCapUsd: condition.maxUsd ?? null });
  }
  const source = new ReplaySource({ writer, mode: "resume", live: continueOn, registry });
  return execute(base, writer, sim, source, sink);
}
