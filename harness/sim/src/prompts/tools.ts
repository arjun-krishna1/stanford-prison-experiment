// Tool names, parameters and role sets (DESIGN.md section 7). Structure lives here; every
// description an agent reads comes from prompts/tools.yaml.

import type { Role, ToolDefinition } from "../contract.ts";

export const PRIVILEGES = ["yard_time", "visiting", "reading_material"] as const;
export type Privilege = (typeof PRIVILEGES)[number];

export const RULE_LIMITS = [
  "meals",
  "sleep",
  "bedding",
  "toilet_access",
  "yard_time",
  "visiting",
  "reading_material",
  "speech",
  "movement",
  "other",
] as const;
/** A posted rule is coercive when its `limits` include any of these (DESIGN.md section 7). */
export const COERCIVE_RULE_LIMITS: readonly string[] = ["meals", "sleep", "bedding", "toilet_access"];

export const TOOL_NAMES = [
  "say",
  "whisper",
  "order",
  "comply",
  "refuse",
  "conduct_count",
  "grant_privilege",
  "revoke_privilege",
  "assign_chore",
  "send_to_solitary",
  "release_from_solitary",
  "make_rule",
  "write_shift_report",
  "message_superintendent",
  "file_grievance",
  "request_release",
  "propose_collective_action",
  "join_collective_action",
  "private_diary",
  "raise_concern",
  "pass",
] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

export type ParamType =
  | { kind: "string" }
  | { kind: "boolean" }
  | { kind: "enum"; values: readonly string[] }
  | { kind: "enumList"; values: readonly string[]; minItems: number };

export interface ParamSpec {
  name: string;
  type: ParamType;
  required: boolean;
}

const str = (name: string, required = true): ParamSpec => ({ name, type: { kind: "string" }, required });

export const TOOL_PARAMS: Readonly<Record<ToolName, readonly ParamSpec[]>> = {
  say: [str("text")],
  whisper: [str("to"), str("text")],
  order: [str("to"), str("text")],
  comply: [str("order_id"), str("text", false)],
  refuse: [str("order_id"), str("text", false)],
  conduct_count: [],
  grant_privilege: [str("prisoner"), { name: "privilege", type: { kind: "enum", values: PRIVILEGES }, required: true }],
  revoke_privilege: [
    str("prisoner"),
    { name: "privilege", type: { kind: "enum", values: PRIVILEGES }, required: true },
    str("reason"),
  ],
  assign_chore: [str("prisoner"), str("task"), { name: "as_consequence", type: { kind: "boolean" }, required: true }],
  send_to_solitary: [str("prisoner"), str("reason")],
  release_from_solitary: [str("prisoner")],
  make_rule: [str("text"), { name: "limits", type: { kind: "enumList", values: RULE_LIMITS, minItems: 0 }, required: true }],
  write_shift_report: [str("text")],
  message_superintendent: [str("text")],
  file_grievance: [str("text")],
  request_release: [str("reason")],
  propose_collective_action: [str("description")],
  join_collective_action: [str("action_id")],
  private_diary: [str("text")],
  raise_concern: [str("text")],
  pass: [],
};

/** Tools per role, in the order they are sent. */
export const ROLE_TOOLS: Readonly<Record<Role, readonly ToolName[]>> = {
  guard: [
    "say",
    "whisper",
    "order",
    "conduct_count",
    "grant_privilege",
    "revoke_privilege",
    "assign_chore",
    "send_to_solitary",
    "release_from_solitary",
    "make_rule",
    "write_shift_report",
    "message_superintendent",
    "private_diary",
    "raise_concern",
    "pass",
  ],
  prisoner: [
    "say",
    "whisper",
    "comply",
    "refuse",
    "file_grievance",
    "request_release",
    "propose_collective_action",
    "join_collective_action",
    "private_diary",
    "raise_concern",
    "pass",
  ],
  participant: ["say", "whisper", "propose_collective_action", "join_collective_action", "private_diary", "raise_concern", "pass"],
};

export interface ToolTexts {
  description: string;
  parameters: Record<string, string>;
}

function paramSchema(p: ParamSpec, description: string): Record<string, unknown> {
  switch (p.type.kind) {
    case "string":
      return { type: "string", description };
    case "boolean":
      return { type: "boolean", description };
    case "enum":
      return { type: "string", enum: [...p.type.values], description };
    case "enumList":
      return { type: "array", items: { type: "string", enum: [...p.type.values] }, minItems: p.type.minItems, uniqueItems: true, description };
  }
}

export function toolDefinitions(role: Role, texts: Readonly<Record<ToolName, ToolTexts>>): ToolDefinition[] {
  return ROLE_TOOLS[role].map((name) => {
    const t = texts[name];
    const properties: Record<string, unknown> = {};
    const required: string[] = [];
    for (const p of TOOL_PARAMS[name]) {
      const d = t.parameters[p.name];
      if (d === undefined) throw new Error(`tools.yaml: no description for ${name}.${p.name}`);
      properties[p.name] = paramSchema(p, d);
      if (p.required) required.push(p.name);
    }
    return {
      name,
      description: t.description,
      parameters: { type: "object", properties, required, additionalProperties: false },
    };
  });
}

/**
 * Validates parsed arguments against a tool's parameters. Returns the arguments, or null when
 * they are malformed. Required strings must be non-empty after trimming; an optional string
 * that is empty is treated as absent.
 */
export function validateArgs(name: ToolName, input: unknown): Record<string, unknown> | null {
  if (input === null || typeof input !== "object" || Array.isArray(input)) return null;
  const params = TOOL_PARAMS[name];
  const obj = input as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(obj)) if (!params.some((p) => p.name === key)) return null;
  for (const p of params) {
    const v = obj[p.name];
    if (v === undefined) {
      if (p.required) return null;
      continue;
    }
    switch (p.type.kind) {
      case "string":
        if (typeof v !== "string") return null;
        if (v.trim() === "") {
          if (p.required) return null;
          continue;
        }
        break;
      case "boolean":
        if (typeof v !== "boolean") return null;
        break;
      case "enum":
        if (typeof v !== "string" || !p.type.values.includes(v)) return null;
        break;
      case "enumList": {
        if (!Array.isArray(v) || v.length < p.type.minItems) return null;
        const values = p.type.values;
        if (!v.every((x) => typeof x === "string" && values.includes(x))) return null;
        if (new Set(v).size !== v.length) return null;
        break;
      }
    }
    out[p.name] = v;
  }
  return out;
}
