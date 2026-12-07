// The ledger and the budget guard: Python-compatible lines, incremental totals across writers,
// per-provider monthly caps from the environment, the per-run cap, and that tests never touch
// the tracked ledger.
import { test } from "node:test";
import assert from "node:assert/strict";
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { BudgetExceededError } from "../../src/contract.ts";
import { BudgetConfigError, BudgetGuard, DEFAULT_LEDGER_PATH, Ledger, ledgerPath } from "../../src/trace/ledger.ts";
import { REPO_ROOT, tmp } from "../llm/helpers.ts";
import { existsSync } from "node:fs";

test("SPE_LEDGER_PATH selects the ledger; the default is the tracked one", () => {
  assert.equal(ledgerPath({}), DEFAULT_LEDGER_PATH);
  assert.ok(DEFAULT_LEDGER_PATH.endsWith("ledger/ledger.jsonl"));
  assert.equal(ledgerPath({ SPE_LEDGER_PATH: "/x/y.jsonl" }), "/x/y.jsonl");
  assert.equal(ledgerPath({ SPE_LEDGER_PATH: "~/l.jsonl", HOME: "/home/z" }), "/home/z/l.jsonl");
});

test("totals per provider and month; lines without a provider count as anthropic", () => {
  const path = join(tmp("spe-sim-ledger-"), "ledger.jsonl");
  const l = new Ledger(path);
  const month = new Date().toISOString().slice(0, 7);
  l.append({ run_id: "r1", provider: "openai", cost_usd: 1.5 });
  l.append({ run_id: "r1", cost_usd: 2 });
  l.append({ run_id: "r2", provider: "hf", cost_usd: 0.25 });
  appendFileSync(path, JSON.stringify({ ts: "2020-01-01T00:00:00.000+00:00", provider: "openai", cost_usd: 100, run_id: "old" }) + "\n");
  assert.equal(l.monthTotal("openai"), 1.5);
  assert.equal(l.monthTotal("anthropic"), 2);
  assert.equal(l.monthTotal("hf"), 0.25);
  assert.equal(l.monthTotal(), 3.75);
  assert.equal(l.runTotal("r1"), 3.5);
  assert.match(readFileSync(path, "utf8").split("\n")[0]!, new RegExp(`^\\{"cost_usd": 1\\.5, "provider": "openai", "run_id": "r1", "ts": "${month}-\\d\\dT\\d\\d:\\d\\d:\\d\\d\\.\\d{3}\\+00:00"\\}$`));
  // A partial line (another writer mid-append) is not read until complete.
  appendFileSync(path, '{"provider": "openai", "cost_usd": 7');
  assert.equal(l.monthTotal("openai"), 1.5);
  appendFileSync(path, `, "ts": "${month}-01T00:00:00.000+00:00"}\n`);
  assert.equal(l.monthTotal("openai"), 8.5);
  // A rewritten file is re-read from the start.
  writeFileSync(path, JSON.stringify({ provider: "openai", cost_usd: 0.5, ts: `${month}-02T00:00:00.000+00:00` }) + "\n");
  assert.equal(l.monthTotal("openai"), 0.5);
});

test("Python reads what we write (spe.ledger totals agree)", { skip: !existsSync(join(REPO_ROOT, ".venv", "bin", "python")) && "no project venv" }, () => {
  const path = join(tmp("spe-sim-ledger-"), "ledger.jsonl");
  const l = new Ledger(path);
  l.append({ run_id: "r1", provider: "openai", cost_usd: 0.125 });
  l.append({ run_id: "r1", provider: "hf", cost_usd: 0.5 });
  const py = `import sys; from spe.ledger import Ledger; l = Ledger(sys.argv[1]); print(l.month_total(provider="openai"), l.month_total(provider="hf"), l.run_total("r1"))`;
  const r = spawnSync(join(REPO_ROOT, ".venv", "bin", "python"), ["-c", py, path], { cwd: REPO_ROOT, encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr);
  assert.equal(r.stdout.trim(), "0.125 0.5 0.625");
});

test("budget guard: caps from the environment, per-run cap, config errors", () => {
  const path = join(tmp("spe-sim-ledger-"), "ledger.jsonl");
  const ledger = new Ledger(path);
  const g = BudgetGuard.fromEnv({ provider: "openai", ledger, env: { SPE_OPENAI_BUDGET_USD_MONTH: "1" } });
  assert.equal(g.monthCapUsd, 1);
  g.check("r", 0.99);
  ledger.append({ provider: "openai", cost_usd: 0.5, run_id: "r" });
  assert.throws(() => g.check("r", 0.51), (e: unknown) => e instanceof BudgetExceededError && /SPE_OPENAI_BUDGET_USD_MONTH=\$1\.00/.test(e.message));
  assert.equal(BudgetGuard.fromEnv({ provider: "anthropic", ledger, env: {} }).monthCapUsd, 100);
  assert.equal(BudgetGuard.fromEnv({ provider: "hf", ledger, env: {} }).monthCapUsd, 20);
  assert.throws(() => BudgetGuard.fromEnv({ provider: "hf", ledger, env: { SPE_HF_BUDGET_USD_MONTH: "lots" } }), BudgetConfigError);
  const run = BudgetGuard.fromEnv({ provider: "openai", ledger, env: {}, runCapUsd: 0.6 });
  run.check("r", 0.1);
  assert.throws(() => run.check("r", 0.11), /run budget/);
  assert.throws(() => run.check(null, 0.01), /no run_id/);
});

test("tests never touch the tracked ledger", () => {
  // Every rig in test/llm sets SPE_LEDGER_PATH; this checks the process default as well.
  assert.notEqual(process.env.SPE_LEDGER_PATH ?? "", DEFAULT_LEDGER_PATH);
});
