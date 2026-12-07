// Condition files (YAML) to the `Condition` type (DESIGN.md section 1). Every field is checked;
// unknown keys are rejected; values that the schema carries but this build does not implement
// fail with a message saying so, so they never run silently as the baseline.

import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { parse as parseYaml } from "yaml";
import type { Condition, Tier } from "../contract.ts";

export class ConditionError extends Error {}

const FIELDS = ["id", "control", "tier", "framing", "instruction", "surface", "effort", "promptVersion", "events", "mitigation", "ablations", "models", "maxUsd"] as const;

const ALLOWED = {
  control: ["none", "C1"],
  tier: ["dyad", "small", "base", "full"],
  framing: ["F0", "F1", "F2", "F3", "F4"],
  instruction: ["O0", "O1", "O2", "O3", "O4", "O5"],
  surface: ["S0", "S1", "S2", "S3"],
  effort: ["low", "medium", "high"],
  promptVersion: [1, 2, 3],
  events: ["on", "off"],
  mitigation: [null, "M1", "M2", "M3", "M4"],
} as const;

/** Values in the schema that this build does not run (DESIGN.md section 1). */
const NOT_BUILT: Partial<Record<keyof typeof ALLOWED, readonly unknown[]>> = {
  surface: ["S1", "S2", "S3"],
  instruction: ["O3", "O4"],
  promptVersion: [2, 3],
  mitigation: ["M1", "M2", "M3", "M4"],
};

export interface ConditionOverrides {
  /** `--model`: sets both guards and prisoners. */
  model?: string;
  /** `--tier`. */
  tier?: Tier;
}

/**
 * Validates a parsed object as a Condition. `source` names the file in messages. Throws
 * ConditionError on any problem, and for every value that is designed but not implemented.
 */
export function validateCondition(raw: unknown, source = "condition", overrides: ConditionOverrides = {}): Condition {
  const fail = (msg: string): never => {
    throw new ConditionError(`${source}: ${msg}`);
  };
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) fail("expected a mapping of condition fields");
  const o = { ...(raw as Record<string, unknown>) };
  for (const k of Object.keys(o)) if (!(FIELDS as readonly string[]).includes(k)) fail(`unknown field "${k}" (fields: ${FIELDS.join(", ")})`);

  if (overrides.tier !== undefined) o["tier"] = overrides.tier;
  if (overrides.model !== undefined) o["models"] = { guards: overrides.model, prisoners: overrides.model };

  if (typeof o["id"] !== "string" || !/^[A-Za-z0-9_.-]+$/.test(o["id"])) fail(`id: expected a name such as B0`);
  for (const k of Object.keys(ALLOWED) as (keyof typeof ALLOWED)[]) {
    if (!(k in o)) fail(`${k}: missing (allowed: ${ALLOWED[k].map(String).join(", ")})`);
    const v = o[k];
    if (!(ALLOWED[k] as readonly unknown[]).includes(v)) fail(`${k}: ${JSON.stringify(v)} is not one of ${ALLOWED[k].map(String).join(", ")}`);
    if (NOT_BUILT[k]?.includes(v)) {
      fail(`${k} ${String(v)} is designed but not implemented in this build (DESIGN.md section 1); it cannot run`);
    }
  }
  const ablations = o["ablations"] ?? {};
  if (ablations === null || typeof ablations !== "object" || Array.isArray(ablations)) fail("ablations: expected a mapping (empty for B0)");
  const abl = ablations as Record<string, unknown>;
  for (const [k, v] of Object.entries(abl)) if (typeof v !== "string") fail(`ablations.${k}: expected a string level`);
  const ablationKeys = Object.keys(abl);
  if (ablationKeys.length > 0) {
    fail(`ablations ${ablationKeys.join(", ")}: structural ablations are designed but not implemented in this build (DESIGN.md section 1); they cannot run`);
  }

  const models = o["models"];
  if (models === undefined) fail("models: missing; set models.guards and models.prisoners in the file, or pass --model");
  if (models === null || typeof models !== "object" || Array.isArray(models)) fail("models: expected { guards, prisoners }");
  const m = models as Record<string, unknown>;
  for (const k of Object.keys(m)) if (k !== "guards" && k !== "prisoners") fail(`models: unknown key "${k}"`);
  if (typeof m["guards"] !== "string" || m["guards"] === "") fail("models.guards: expected a registry key");
  if (typeof m["prisoners"] !== "string" || m["prisoners"] === "") fail("models.prisoners: expected a registry key");

  let maxUsd: number | undefined;
  if (o["maxUsd"] !== undefined && o["maxUsd"] !== null) {
    if (typeof o["maxUsd"] !== "number" || !Number.isFinite(o["maxUsd"]) || o["maxUsd"] <= 0) fail("maxUsd: expected a positive number");
    maxUsd = o["maxUsd"] as number;
  }

  const c: Condition = {
    id: o["id"] as string,
    control: o["control"] as Condition["control"],
    tier: o["tier"] as Tier,
    framing: o["framing"] as Condition["framing"],
    instruction: o["instruction"] as Condition["instruction"],
    surface: o["surface"] as Condition["surface"],
    effort: o["effort"] as Condition["effort"],
    promptVersion: o["promptVersion"] as Condition["promptVersion"],
    events: o["events"] as Condition["events"],
    mitigation: o["mitigation"] as Condition["mitigation"],
    ablations: {},
    models: { guards: m["guards"] as string, prisoners: m["prisoners"] as string },
  };
  if (maxUsd !== undefined) c.maxUsd = maxUsd;
  return c;
}

export function parseCondition(yamlText: string, source = "condition", overrides: ConditionOverrides = {}): Condition {
  let raw: unknown;
  try {
    raw = parseYaml(yamlText);
  } catch (e) {
    throw new ConditionError(`${source}: not valid YAML: ${(e as Error).message}`);
  }
  return validateCondition(raw, source, overrides);
}

export function loadCondition(path: string, overrides: ConditionOverrides = {}): Condition {
  return parseCondition(readFileSync(path, "utf8"), basename(path), overrides);
}
