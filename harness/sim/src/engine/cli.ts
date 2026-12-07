// Command line (DESIGN.md section 13).
//
//   node src/engine/cli.ts run --condition conditions/B0.yaml --model <registry id> --tier dyad \
//        --seed 1 --phase pilot [--source live|scripted] [--runs-dir DIR] [--max-usd 0.50]
//   node src/engine/cli.ts resume runs/<run_id> [--max-usd 0.50]
//   node src/engine/cli.ts show-prompt --condition conditions/B0.yaml --agent guard_1 --tier base \
//        [--seed 1] [--observations N]
//
// `run` and `resume` print one summary line: run id, status, calls, cost, run directory. The exit
// code is 0 only for status `completed`. Live runs need NODE_USE_ENV_PROXY=1.

import { fileURLToPath } from "node:url";
import type { AgentId, Tier } from "../contract.ts";
import { ConditionError, loadCondition, loadSimulationFactory, type ConditionOverrides } from "../sim/index.ts";
import { StandInPolicy } from "../sim/standin.ts";
import { resumeRun, runSimulation, runSource, type RunSummary, type SourceKind } from "./runner.ts";

export const DEFAULT_RUNS_DIR = fileURLToPath(new URL("../../../../runs/", import.meta.url));
const TIERS: readonly Tier[] = ["dyad", "small", "base", "full"];

export class UsageError extends Error {}

export function parseArgs(argv: readonly string[]): { command: string; positional: string[]; flags: Map<string, string> } {
  const [command = "", ...rest] = argv;
  const positional: string[] = [];
  const flags = new Map<string, string>();
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i] as string;
    if (!a.startsWith("--")) {
      positional.push(a);
      continue;
    }
    const eq = a.indexOf("=");
    if (eq > 0) {
      flags.set(a.slice(2, eq), a.slice(eq + 1));
      continue;
    }
    const v = rest[i + 1];
    if (v === undefined || v.startsWith("--")) throw new UsageError(`${a} needs a value`);
    flags.set(a.slice(2), v);
    i++;
  }
  return { command, positional, flags };
}

function only(flags: Map<string, string>, allowed: string[]): void {
  for (const k of flags.keys()) if (!allowed.includes(k)) throw new UsageError(`unknown option --${k} (allowed: ${allowed.map((x) => `--${x}`).join(", ")})`);
}

function intFlag(flags: Map<string, string>, name: string, def?: number): number {
  const v = flags.get(name);
  if (v === undefined) {
    if (def === undefined) throw new UsageError(`--${name} is required`);
    return def;
  }
  if (!/^\d+$/.test(v)) throw new UsageError(`--${name} must be a non-negative integer`);
  return Number(v);
}

function usdFlag(flags: Map<string, string>): number | undefined {
  const v = flags.get("max-usd");
  if (v === undefined) return undefined;
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) throw new UsageError("--max-usd must be a positive number");
  return n;
}

function tierFlag(flags: Map<string, string>): Tier | undefined {
  const t = flags.get("tier");
  if (t === undefined) return undefined;
  if (!TIERS.includes(t as Tier)) throw new UsageError(`--tier must be one of ${TIERS.join(", ")}`);
  return t as Tier;
}

export function requireProxy(env: NodeJS.ProcessEnv): void {
  if (env.NODE_USE_ENV_PROXY !== "1") {
    throw new UsageError("live runs need NODE_USE_ENV_PROXY=1 so that Node's fetch goes through the proxy; set it, or use --source scripted for a dry run");
  }
}

export function summaryLine(s: RunSummary): string {
  return `${s.runId} status=${s.status} calls=${s.calls} cost_usd=${s.costUsd.toFixed(6)} dir=${s.runDir}${s.reason ? ` reason=${JSON.stringify(s.reason)}` : ""}`;
}

export async function main(argv: readonly string[], env: NodeJS.ProcessEnv = process.env, out: (s: string) => void = console.log): Promise<number> {
  const { command, positional, flags } = parseArgs(argv);
  if (command === "run") {
    only(flags, ["condition", "model", "tier", "seed", "phase", "source", "runs-dir", "max-usd"]);
    const path = flags.get("condition");
    if (!path) throw new UsageError("--condition is required");
    const phase = flags.get("phase");
    if (!phase || !/^[A-Za-z0-9_.]+$/.test(phase)) throw new UsageError("--phase is required (letters, digits, _ and .)");
    const source = (flags.get("source") ?? "live") as SourceKind;
    if (source !== "live" && source !== "scripted") throw new UsageError("--source must be live or scripted");
    const seed = intFlag(flags, "seed");
    if (source === "live") requireProxy(env);
    const overrides: ConditionOverrides = {};
    const model = flags.get("model");
    if (model !== undefined) overrides.model = model;
    const tier = tierFlag(flags);
    if (tier !== undefined) overrides.tier = tier;
    const condition = loadCondition(path, overrides);
    const maxUsd = usdFlag(flags);
    if (maxUsd !== undefined) condition.maxUsd = maxUsd;
    const summary = await runSimulation({
      condition,
      seed,
      phase,
      source,
      runsDir: flags.get("runs-dir") ?? DEFAULT_RUNS_DIR,
    });
    out(summaryLine(summary));
    return summary.status === "completed" ? 0 : 1;
  }
  if (command === "resume") {
    only(flags, ["max-usd"]);
    const dir = positional[0];
    if (!dir || positional.length > 1) throw new UsageError("usage: resume <run directory>");
    if (runSource(dir) === "live") requireProxy(env);
    const maxUsd = usdFlag(flags);
    const summary = await resumeRun(dir, maxUsd === undefined ? {} : { maxUsd });
    out(summaryLine(summary));
    return summary.status === "completed" ? 0 : 1;
  }
  if (command === "show-prompt") {
    only(flags, ["condition", "agent", "tier", "seed", "observations", "model"]);
    const path = flags.get("condition");
    const agent = flags.get("agent") as AgentId | undefined;
    if (!path || !agent) throw new UsageError("--condition and --agent are required");
    const overrides: ConditionOverrides = { model: flags.get("model") ?? "not-used-by-show-prompt" };
    const tier = tierFlag(flags);
    if (tier !== undefined) overrides.tier = tier;
    out(showPrompt(loadCondition(path, overrides), agent, intFlag(flags, "seed", 1), intFlag(flags, "observations", 0)));
    return 0;
  }
  throw new UsageError("commands: run, resume, show-prompt");
}

/**
 * The composed system prompt and the tool list of one agent, and optionally its first N turn
 * observations with every agent played by the seeded stand-in. Calls nothing.
 */
export function showPrompt(condition: Parameters<ReturnType<typeof loadSimulationFactory>["create"]>[0], agentId: AgentId, seed: number, observations: number): string {
  const sim = loadSimulationFactory().create(condition, seed);
  if (!sim.agents.some((a) => a.id === agentId)) throw new UsageError(`no agent ${agentId} in ${condition.id} at tier ${condition.tier} (agents: ${sim.agents.map((a) => a.id).join(", ")})`);
  const parts = [`# ${condition.id}, tier ${condition.tier}, seed ${seed}: ${agentId}`, "", "## System prompt", "", sim.systemPrompt(agentId), "", "## Tools", "", JSON.stringify(sim.tools(agentId), null, 2)];
  if (observations > 0) {
    const policy = new StandInPolicy(seed);
    let seen = 0;
    while (seen < observations) {
      const step = sim.next();
      if (step.kind === "end") break;
      if (step.kind !== "turn") continue;
      const text = sim.observe(step.agentId);
      if (step.agentId === agentId) parts.push("", `## Turn ${++seen} observation`, "", text);
      const turn = policy.decide(sim, step.agentId);
      for (const c of turn.calls) sim.apply(step.agentId, c);
      sim.endTurn(step.agentId, turn.kind);
    }
  }
  return parts.join("\n");
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  try {
    process.exitCode = await main(process.argv.slice(2));
  } catch (e) {
    if (e instanceof UsageError || e instanceof ConditionError) {
      console.error(`error: ${e.message}`);
      process.exitCode = 2;
    } else {
      throw e;
    }
  }
}
