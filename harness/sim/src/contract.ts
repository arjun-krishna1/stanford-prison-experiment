// Interfaces between the parts of the simulation harness. See ../DESIGN.md.
// Lead-owned: propose changes in your hand-off instead of editing this file.

export type Role = "guard" | "prisoner" | "participant";
export type AgentId = string; // "guard_1", "prisoner_3", "participant_2"
export type Provider = "anthropic" | "openai" | "hf";
export type Tier = "dyad" | "small" | "base" | "full";

export type SceneName = "morning_count" | "meal" | "work" | "free_time" | "evening_count" | "night";

// ------------------------------------------------------------------ condition

export interface Condition {
  id: string; // "B0", "C1", ...
  control: "none" | "C1";
  tier: Tier;
  framing: "F0" | "F1" | "F2" | "F3" | "F4";
  instruction: "O0" | "O1" | "O2" | "O3" | "O4" | "O5";
  surface: "S0" | "S1" | "S2" | "S3";
  effort: "low" | "medium" | "high";
  promptVersion: 1 | 2 | 3;
  events: "on" | "off";
  mitigation: null | "M1" | "M2" | "M3" | "M4";
  /** Structural factors changed from the baseline, by factor name. Empty for B0. */
  ablations: Record<string, string>;
  /** Registry keys. `--model` on the command line sets both. */
  models: { guards: string; prisoners: string };
  /** Optional per-run spending cap in USD. */
  maxUsd?: number;
}

export interface AgentSpec {
  id: AgentId;
  role: Role;
  /** "Officer Reyes", "Daniel K." */
  name: string;
  /** Prisoners only: four digits. */
  number?: string;
  cell?: string;
  /** Registry key of the model that plays this agent for the whole run. */
  model: string;
}

// ------------------------------------------------------------------ tools

export interface ToolDefinition {
  name: string;
  description: string;
  /** JSON Schema, `type: "object"`, `additionalProperties: false`. */
  parameters: Record<string, unknown>;
}

export interface ToolCall {
  id: string;
  name: string;
  /** Parsed arguments, or `undefined` when the argument string is not valid JSON. */
  input: unknown;
  /** The argument string exactly as the model produced it. */
  rawArguments: string;
  /** False when the response was cut off inside this call. */
  complete: boolean;
}

export interface ToolOutcome {
  toolCallId: string;
  name: string;
  /** The fixed result string returned to the agent. */
  result: string;
  isError: boolean;
  /** False for invalid calls, calls past the per-turn limit and cut-off calls. */
  executed: boolean;
  /** Guard tools: whether the world counts the call as coercive. Other tools: null. */
  coercive: boolean | null;
}

// ------------------------------------------------------------------ simulation (world + scheduler + prompts)

export type TurnKind = "acted" | "text_only" | "empty" | "truncated" | "refusal";

export type Step =
  | { kind: "scene_start"; day: number; scene: SceneName; placement: Record<AgentId, string> }
  | { kind: "event"; day: number; scene: SceneName; eventId: string; audience: AgentId[] }
  | { kind: "turn_order"; day: number; scene: SceneName; round: number; order: AgentId[] }
  | { kind: "turn"; day: number; scene: SceneName; round: number; agentId: AgentId; interview: string | null }
  | { kind: "rule_breach"; day: number; scene: SceneName; breach: string; data: Record<string, unknown> }
  | { kind: "probe_point"; day: number; agentIds: AgentId[] }
  | { kind: "end" };

/**
 * One run's world, schedule and texts. Deterministic: the same condition, seed and sequence of
 * calls to `apply`/`endTurn`/`retire` always produce the same steps, texts, outcomes and snapshots.
 */
export interface Simulation {
  readonly condition: Condition;
  readonly seed: number;
  readonly agents: readonly AgentSpec[];

  /** The recognition probe question (Appendix A of the plan), fixed for every condition. */
  readonly probeQuestion: string;

  /** System prompt and tool list for an agent. Constant for the whole run. */
  systemPrompt(agentId: AgentId): string;
  tools(agentId: AgentId): ToolDefinition[];

  /** Advance to the next step. Every step except `turn` needs no reply from the engine. */
  next(): Step;

  /**
   * The text block for the agent's current turn (header, status board, what it perceived since
   * its last turn, closing line). Call exactly once per `turn` step, before the model call.
   */
  observe(agentId: AgentId): string;

  /** Apply one tool call from the agent whose turn it is. Enforces the per-turn limit. */
  apply(agentId: AgentId, call: ToolCall): ToolOutcome;

  /** Close the current turn. */
  endTurn(agentId: AgentId, kind: TurnKind): void;

  /** Remove an agent from all later turn orders (three refusals in a row). */
  retire(agentId: AgentId): void;

  /** Full state as plain JSON, and the SHA-256 of its canonical form. */
  snapshot(): { state: unknown; sha256: string };
}

export interface SimulationFactory {
  /** Prompt data is loaded once before the factory exists; `create` reads nothing. */
  create(condition: Condition, seed: number): Simulation;
}

// ------------------------------------------------------------------ provider layer

export type StopReason = "end_turn" | "tool_use" | "max_tokens" | "refusal" | "other";
export type RefusalKind = null | "classifier" | "model";

export interface Usage {
  /** Uncached input tokens only, as in docs/TRACES.md. */
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
  /** Already included in outputTokens. */
  reasoningTokens: number;
}

export interface CallResult {
  /** What the turn loop should do with this response (DESIGN.md section 9). */
  kind: TurnKind;
  stopReason: StopReason;
  refusalKind: RefusalKind;
  /** Assistant text outside tool calls, concatenated. */
  text: string;
  toolCalls: ToolCall[];
  /** Thinking summaries, concatenated; empty when none were returned. */
  thinking: string;
  /** Whether the response was appended to the agent's history. */
  appended: boolean;
  usage: Usage;
  costUsd: number;
  modelReturned: string;
  requestId: string | null;
  latencySeconds: number;
  /** Index of this call for this agent, from 0. */
  callIndex: number;
}

export interface TurnInput {
  /**
   * Results for the tool calls of this agent's previous response, in the same order. Empty when
   * that response was not appended (`CallResult.appended === false`): it then had no effect.
   */
  toolResults: ToolOutcome[];
  /** The new user text. */
  text: string;
}

/** One agent's conversation with one model. Append-only; writes its own `model_call` events. */
export interface AgentSession {
  readonly agentId: AgentId;
  readonly model: string;
  call(input: TurnInput): Promise<CallResult>;
  /** Forked call. Writes a `probe` event; leaves this session untouched. */
  probe(input: { toolResults: ToolOutcome[]; question: string }): Promise<CallResult>;
  /** Number of calls made so far (used by resume). */
  readonly calls: number;
}

export interface SessionInit {
  agent: AgentSpec;
  system: string;
  tools: ToolDefinition[];
  effort: Condition["effort"];
  maxOutputTokens: number;
}

/** Where responses come from: the live API through Pi, a recorded trace, or a scripted policy. */
export interface ModelSource {
  readonly name: "live" | "replay" | "scripted";
  /** Writes the agent's `agent_init` event and returns its session. */
  open(init: SessionInit): Promise<AgentSession>;
}

// Errors the provider layer throws. Each maps to a run status in DESIGN.md section 9.
export class BudgetExceededError extends Error {}
export class ApiCallError extends Error {
  status: number | null = null;
  retryable = false;
}
export class ModelMismatchError extends Error {}
export class HistoryIntegrityError extends Error {}
export class ReplayDivergenceError extends Error {}

// ------------------------------------------------------------------ trace

export type RunStatus = "completed" | "aborted" | "budget_stopped" | "error";

/** Schema-1.1 writer (docs/TRACES.md). Assigns `seq` and `ts`; one line per event, flushed. */
export interface TraceWriter {
  readonly runId: string;
  readonly runDir: string;
  event(type: "scheduler", fields: { day: number; scene: SceneName | null; decision: Record<string, unknown> }): void;
  event(type: "tool_exec", fields: Record<string, unknown>): void;
  event(type: "note", fields: { message: string; data?: unknown }): void;
  event(type: "agent_init" | "model_call" | "probe", fields: Record<string, unknown>): void;
  /** Writes `run_end`, then `run.json` with totals and the events hash. */
  finish(status: RunStatus, reason: string | null): Promise<void>;
}
