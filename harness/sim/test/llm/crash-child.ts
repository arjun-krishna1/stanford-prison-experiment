// Child process for the crash test in sources.test.ts: starts a live run against the mock, makes
// one call, then sends a second request that the mock never answers. The parent kills this
// process while that request is in flight (after its write-ahead `sent` record).
import { join } from "node:path";
import { LiveSource } from "../../src/llm/live.ts";
import { getModel } from "../../src/llm/registry.ts";
import { Ledger } from "../../src/trace/ledger.ts";
import { JsonlTraceWriter } from "../../src/trace/writer.ts";
import { CONDITION, agent, init, outcome } from "./helpers.ts";

const [baseUrls, runsDir, ledgerPath, model] = [JSON.parse(process.env.CRASH_BASE_URLS!), process.env.CRASH_RUNS_DIR!, process.env.CRASH_LEDGER!, process.env.CRASH_MODEL!];
const env = { SPE_LEDGER_PATH: ledgerPath, SPE_ANTHROPIC_API_KEY: "sk-ant-test-placeholder-not-a-key" };
const writer = JsonlTraceWriter.create({
  runsDir,
  runId: "sim-test-crash",
  phase: "test",
  condition: CONDITION,
  models: { a: { model, role: "guard", provider: getModel(model).provider } },
  seed: 1,
});
const live = new LiveSource({ writer, env, ledger: new Ledger(ledgerPath), baseUrls, maxRetries: 0, wireLogPath: join(writer.runDir, "wire.jsonl") });
const s = await live.open(init(agent("a", model)));
const c0 = await s.call({ toolResults: [], text: "T1" });
process.stdout.write("call0-done\n");
await s.call({ toolResults: c0.toolCalls.map((c) => outcome(c.id, c.name)), text: "T2" });
process.stdout.write("call1-answered (unexpected)\n");
