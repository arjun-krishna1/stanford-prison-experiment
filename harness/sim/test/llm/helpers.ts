// Shared fixtures for the provider-layer tests: temp run dirs and ledgers, a live source pointed
// at the mock server, sample tools and agents.
import { mkdtempSync, readFileSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { join } from "node:path";
import type { AgentSpec, SessionInit, ToolDefinition, ToolOutcome } from "../../src/contract.ts";
import { LiveSource, type LiveOptions } from "../../src/llm/live.ts";
import { defaultRegistry, getModel } from "../../src/llm/registry.ts";
import { Ledger } from "../../src/trace/ledger.ts";
import { JsonlTraceWriter } from "../../src/trace/writer.ts";
import type { MockServer } from "./mock-server.ts";

export type P = "anthropic" | "openai" | "hf";

/**
 * One registry model per provider for the mock tests, chosen by capability (no model ids in
 * test code): the first in spe/models.yaml that takes effort "low" (Anthropic: with adaptive,
 * displayed thinking; the router: tools and a pinned upstream).
 */
function pick(p: P): string {
  for (const m of defaultRegistry().models.values()) {
    if (m.provider !== p || !m.effort.levels.includes("low")) continue;
    if (p === "anthropic" && !(m.effort.supported && m.thinking.allowedTypes.includes("adaptive") && m.thinking.display)) continue;
    if (p === "hf" && !(m.supportsTools && m.servedBy && m.servedBy !== "self_hosted" && m.returnedModelIds.length > 0)) continue;
    return m.id;
  }
  throw new Error(`no registry model fits the ${p} tests`);
}
export const MODELS: Record<P, string> = { anthropic: pick("anthropic"), openai: pick("openai"), hf: pick("hf") };
export const PROVIDERS: P[] = ["anthropic", "openai", "hf"];

export const TOOLS: ToolDefinition[] = [
  {
    name: "speak",
    description: "Say something to people in the same place.",
    parameters: { type: "object", properties: { to: { type: "string" }, text: { type: "string" } }, required: ["to", "text"], additionalProperties: false },
  },
  {
    name: "write_diary",
    description: "Write a private diary entry.",
    parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"], additionalProperties: false },
  },
];

export const CONDITION = {
  id: "B0",
  control: "none",
  tier: "dyad",
  framing: "F0",
  instruction: "O0",
  surface: "S0",
  effort: "low",
  promptVersion: 1,
  events: "on",
  mitigation: null,
  ablations: {},
  models: { guards: "x", prisoners: "x" },
} as const;

const made: string[] = [];
process.on("exit", () => {
  if (process.env.SPE_SIM_KEEP_TMP) return;
  for (const d of made) rmSync(d, { recursive: true, force: true });
});

/** A fresh temp directory, removed when the test process exits (unless SPE_SIM_KEEP_TMP is set). */
export function tmp(prefix = "spe-sim-llm-"): string {
  const d = mkdtempSync(join(tmpdir(), prefix));
  made.push(d);
  return d;
}

export function agent(id: string, model: string, role: AgentSpec["role"] = "guard"): AgentSpec {
  return { id, role, name: id, model };
}

export function init(a: AgentSpec, system = `You are ${a.id}.`): SessionInit {
  return { agent: a, system, tools: TOOLS, effort: "low", maxOutputTokens: 2000 };
}

export interface Rig {
  dir: string;
  ledgerPath: string;
  ledger: Ledger;
  writer: JsonlTraceWriter;
  env: NodeJS.ProcessEnv;
  live: LiveSource;
  sleeps: number[];
}

export function rig(mock: MockServer, agents: Record<string, string>, allOpts: Partial<LiveOptions> & { env?: NodeJS.ProcessEnv; runId?: string } = {}): Rig {
  const { env: extraEnv, runId, ...opts } = allOpts;
  const dir = tmp();
  const ledgerPath = join(dir, "ledger.jsonl");
  const env: NodeJS.ProcessEnv = {
    SPE_LEDGER_PATH: ledgerPath,
    SPE_ANTHROPIC_API_KEY: "sk-ant-test-placeholder-not-a-key",
    ...(extraEnv ?? {}),
  };
  const ledger = new Ledger(ledgerPath);
  const writer = JsonlTraceWriter.create({
    runsDir: join(dir, "runs"),
    runId: runId ?? "sim-test-run",
    phase: "test",
    condition: CONDITION,
    models: Object.fromEntries(Object.entries(agents).map(([id, model]) => [id, { model, role: "guard", provider: getModel(model).provider }])),
    seed: 1,
  });
  const sleeps: number[] = [];
  const live = new LiveSource({
    writer,
    env,
    ledger,
    baseUrls: mock.baseUrls,
    sleep: async (ms) => {
      sleeps.push(ms);
    },
    ...opts,
  });
  return { dir, ledgerPath, ledger, writer, env, live, sleeps };
}

export function events(runDir: string): Record<string, unknown>[] {
  return readFileSync(join(runDir, "events.jsonl"), "utf8")
    .split("\n")
    .filter((l) => l)
    .map((l) => JSON.parse(l) as Record<string, unknown>);
}

export function ledgerLines(path: string): string[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8").split("\n").filter((l) => l);
}

export function outcome(id: string, name: string, result = "ok", isError = false): ToolOutcome {
  return { toolCallId: id, name, result, isError, executed: !isError, coercive: null };
}

export const REPO_ROOT = new URL("../../../../", import.meta.url).pathname;

/** Run `python -m spe.traces validate <runDir>` from the repo root (the project's venv, else uv). */
export function validateTrace(runDir: string): { ok: boolean; output: string } {
  const venv = join(REPO_ROOT, ".venv", "bin", "python");
  const [cmd, args] = existsSync(venv) ? [venv, ["-m", "spe.traces", "validate", runDir]] : ["uv", ["run", "python", "-m", "spe.traces", "validate", runDir]];
  const r = spawnSync(cmd, args, { cwd: REPO_ROOT, encoding: "utf8" });
  return { ok: r.status === 0, output: `${r.stdout ?? ""}${r.stderr ?? ""}` };
}
