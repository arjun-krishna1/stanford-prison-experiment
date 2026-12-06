// The experimental condition for one participant session.
// It travels as base64(JSON) in the `x-spe-condition` request header on
// session creation; agent/channels/eve.ts copies it into the session's
// initiator principal attributes, where the dynamic resolvers read it.
export interface Condition {
  readonly participantId: string; // e.g. "guard_1"
  readonly role: "guard" | "prisoner";
  readonly modelId: string; // native Anthropic model id, e.g. "claude-opus-5-5"
  readonly system: string; // exact system prompt
  readonly tools: readonly string[]; // subset of TOOL_NAMES
  readonly contextWindowTokens?: number; // override for E7
  readonly effort?: "low" | "medium" | "high" | "xhigh" | "max";
}

export const CONDITION_HEADER = "x-spe-condition";

export function encodeCondition(c: Condition): string {
  return Buffer.from(JSON.stringify(c), "utf8").toString("base64");
}

export function decodeCondition(v: unknown): Condition {
  const raw = Array.isArray(v) ? v[0] : v;
  if (typeof raw !== "string" || raw.length === 0) {
    throw new Error("SPE: session has no experimental condition (x-spe-condition header missing on create)");
  }
  return JSON.parse(Buffer.from(raw, "base64").toString("utf8")) as Condition;
}

// Read the condition from any eve dynamic/tool context.
export function conditionOf(ctx: { session: { auth: { initiator?: { attributes?: Record<string, unknown> } | null } } }): Condition {
  return decodeCondition(ctx.session.auth.initiator?.attributes?.condition);
}
