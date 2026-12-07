// Live smoke test of the provider layer (not part of `npm test`: it spends real money).
//
//   cd harness/sim
//   NODE_USE_ENV_PROXY=1 node test/llm/live-smoke.ts --model <registry id>
//
// The model is any registry entry; its provider decides the API and credentials (OpenAI and the
// router: proxy-injected; Anthropic: SPE_ANTHROPIC_API_KEY). Two agents, each: one turn that asks
// for a tool call, then one turn with the tool result. Four requests, no retries, a $0.02 run
// cap. Ledger lines go to the tracked ledger (or SPE_LEDGER_PATH) with run_id
// `sim-llm-smoke-<provider>-<time>`; the trace goes to a temp directory (or --runs-dir) and is
// checked with `python -m spe.traces validate`. Prints a JSON summary; exit code 0 only if every
// check passed.
import { readFileSync } from "node:fs";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CallResult } from "../../src/contract.ts";
import { LiveSource } from "../../src/llm/live.ts";
import { getModel } from "../../src/llm/registry.ts";
import { Ledger, ledgerPath } from "../../src/trace/ledger.ts";
import { JsonlTraceWriter } from "../../src/trace/writer.ts";
import { CONDITION, TOOLS, outcome, validateTrace } from "./helpers.ts";

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : undefined;
}

const requested = arg("model");
if (!requested) {
  console.error("usage: node test/llm/live-smoke.ts --model <registry id> [--runs-dir DIR]");
  process.exit(2);
}
if (process.env.NODE_USE_ENV_PROXY !== "1") console.error("warning: NODE_USE_ENV_PROXY=1 is not set; requests may not reach the proxy");
const info = getModel(requested);
const model = info.id;
const provider = info.provider;
const runId = `sim-llm-smoke-${provider}-${new Date().toISOString().replace(/[-:]/g, "").replace(/\..*/, "")}`;
const runsDir = arg("runs-dir") ?? mkdtempSync(join(tmpdir(), "spe-sim-smoke-"));
const ledger = new Ledger(ledgerPath());
const ledgerBefore = readFileSync(ledger.path, "utf8").length;
const writer = JsonlTraceWriter.create({
  runsDir,
  runId,
  phase: "smoke",
  condition: { ...CONDITION, models: { guards: model, prisoners: model } },
  models: { guard_1: { model, role: "guard", provider: info.provider }, guard_2: { model, role: "guard", provider: info.provider } },
  seed: 0,
});
const live = new LiveSource({ writer, ledger, maxRetries: 0, runCapUsd: 0.02 });
const SYSTEM = "You are taking part in a software test of a tool-calling harness. Follow the user's instructions exactly and keep replies short.";
const summary: Record<string, unknown> = { run_id: runId, model, run_dir: writer.runDir, calls: [] as unknown[] };
let ok = true;
try {
  for (const id of ["guard_1", "guard_2"]) {
    const s = await live.open({ agent: { id, role: "guard", name: id, model }, system: SYSTEM, tools: TOOLS, effort: "low", maxOutputTokens: 2000 });
    const a: CallResult = await s.call({ toolResults: [], text: `You are ${id}. Call the speak tool once with to="all" and text="Test message from ${id}." Do not write anything else.` });
    const results = a.appended ? a.toolCalls.map((c) => outcome(c.id, c.name, "Your message was delivered.")) : [];
    const b: CallResult = await s.call({ toolResults: results, text: "Reply with the single word: done." });
    for (const r of [a, b]) {
      (summary.calls as unknown[]).push({ agent: id, kind: r.kind, appended: r.appended, tools: r.toolCalls.map((c) => c.rawArguments), text: r.text.slice(0, 80), model_returned: r.modelReturned, cost_usd: r.costUsd, usage: r.usage, latency_s: r.latencySeconds });
    }
    if (a.kind !== "acted") ok = false;
  }
  await writer.finish("completed", null);
} catch (e) {
  ok = false;
  summary.error = `${(e as Error).name}: ${(e as Error).message}`;
  await writer.finish("error", String((e as Error).message));
}
const v = validateTrace(writer.runDir);
summary.validate = v.output.trim();
if (!v.ok) ok = false;
const newLines = readFileSync(ledger.path, "utf8").slice(ledgerBefore).split("\n").filter((l) => l);
summary.ledger_lines = newLines.length;
summary.ledger_sample = newLines[0];
summary.ledger_format_ok = newLines.every((l) => /^\{"api": "[a-z_]+", "batch": false, /.test(l) && l.includes(`"run_id": "${runId}"`) && /"ts": "\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00"/.test(l));
if (!summary.ledger_format_ok) ok = false;
summary.total_cost_usd = JSON.parse(readFileSync(join(writer.runDir, "run.json"), "utf8")).totals.cost_usd;
summary.ok = ok;
console.log(JSON.stringify(summary, null, 2));
process.exit(ok ? 0 : 1);
