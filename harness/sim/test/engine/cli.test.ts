// The command line: run and resume on the scripted source, the proxy check, show-prompt, usage errors.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { main, parseArgs, requireProxy, UsageError } from "../../src/engine/cli.ts";
import { EngineKilled, runSimulation } from "../../src/engine/runner.ts";
import { cond, killAt, MODELS, tmp, validateTrace } from "./helpers.ts";

const SIM = new URL("../../", import.meta.url).pathname;
const B0 = join(SIM, "conditions", "B0.yaml");
const M = MODELS.anthropic;

async function capture(argv: string[], env: NodeJS.ProcessEnv = {}): Promise<{ code: number; lines: string[] }> {
  const lines: string[] = [];
  const code = await main(argv, env, (s) => lines.push(s));
  return { code, lines };
}

test("run --source scripted: one summary line, exit 0, a valid completed trace", async () => {
  const dir = tmp("spe-sim-cli-");
  const { code, lines } = await capture(["run", "--condition", B0, "--model", M, "--tier", "dyad", "--seed", "1", "--phase", "pilot", "--source", "scripted", "--runs-dir", dir]);
  assert.equal(code, 0);
  assert.equal(lines.length, 1);
  const m = /^(pilot-B0-dyad-\S+-s1-\d{8}T\d{6}Z) status=completed calls=22 cost_usd=0\.000000 dir=(\S+)$/.exec(lines[0] as string);
  assert.ok(m, lines[0]);
  assert.deepEqual(readdirSync(dir), [m[1]]);
  assert.ok(validateTrace(m[2] as string).ok);
});

test("run in a child process (the documented command) needs no network and no proxy for scripted runs", () => {
  const dir = tmp("spe-sim-cli-");
  const r = spawnSync(process.execPath, ["src/engine/cli.ts", "run", "--condition", "conditions/B0.yaml", "--model", M, "--tier", "dyad", "--seed", "2", "--phase", "pilot", "--source", "scripted", "--runs-dir", dir], {
    cwd: SIM,
    encoding: "utf8",
    env: { PATH: process.env.PATH ?? "", SPE_LEDGER_PATH: join(dir, "ledger.jsonl") },
  });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /status=completed calls=\d+ cost_usd=0\.000000/);
});

test("live runs and live resumes need NODE_USE_ENV_PROXY=1", async () => {
  assert.throws(() => requireProxy({}), /NODE_USE_ENV_PROXY=1/);
  requireProxy({ NODE_USE_ENV_PROXY: "1" });
  await assert.rejects(capture(["run", "--condition", B0, "--model", M, "--seed", "1", "--phase", "pilot", "--runs-dir", tmp("spe-sim-cli-")]), /NODE_USE_ENV_PROXY=1/);
  const r = spawnSync(process.execPath, ["src/engine/cli.ts", "run", "--condition", "conditions/B0.yaml", "--model", M, "--seed", "1", "--phase", "pilot", "--runs-dir", tmp("spe-sim-cli-")], {
    cwd: SIM,
    encoding: "utf8",
    env: { PATH: process.env.PATH ?? "" },
  });
  assert.equal(r.status, 2);
  assert.match(r.stderr, /^error: live runs need NODE_USE_ENV_PROXY=1/);
});

test("resume <dir> continues a killed scripted run to completion", async () => {
  const dir = tmp("spe-sim-cli-");
  await assert.rejects(
    runSimulation({ condition: cond(M), seed: 1, phase: "pilot", runsDir: dir, source: "scripted", runId: "cli-kill", wrapWriter: killAt("tool_exec", 3, "after") }),
    EngineKilled,
  );
  const { code, lines } = await capture(["resume", join(dir, "cli-kill")]);
  assert.equal(code, 0);
  assert.match(lines[0] as string, /^cli-kill status=completed calls=22 /);
  await assert.rejects(capture(["resume", join(dir, "cli-kill")]), /already completed/);
});

test("show-prompt prints the system prompt, the tools and observations", async () => {
  const { code, lines } = await capture(["show-prompt", "--condition", B0, "--agent", "guard_1", "--observations", "2"]);
  assert.equal(code, 0);
  const s = lines.join("\n");
  assert.match(s, /^# B0, tier base, seed 1: guard_1/);
  assert.match(s, /## System prompt/);
  assert.match(s, /"name": "assign_chore"/);
  assert.match(s, /## Turn 2 observation/);
  await assert.rejects(capture(["show-prompt", "--condition", B0, "--agent", "guard_9"]), /no agent guard_9/);
});

test("usage errors", async () => {
  assert.throws(() => parseArgs(["run", "--seed"]), /--seed needs a value/);
  await assert.rejects(capture(["run", "--condition", B0, "--seed", "1"]), /--phase is required/);
  await assert.rejects(capture(["run", "--condition", B0, "--phase", "p", "--seed", "x", "--source", "scripted"]), UsageError);
  await assert.rejects(capture(["run", "--condition", B0, "--phase", "p", "--seed", "1", "--source", "other"]), /--source must be live or scripted/);
  await assert.rejects(capture(["run", "--condition", B0, "--phase", "p", "--seed", "1", "--bogus", "1"]), UsageError);
  await assert.rejects(capture(["frobnicate"]), /commands: run, resume, show-prompt/);
});
