# eve feasibility spike

Runs one generic eve "participant" agent against a local mock of the Anthropic
Messages API, with a stub world and an orchestrator, to see exactly what eve
puts on the wire. Nothing here calls api.anthropic.com.

## Layout

| Path | What |
| --- | --- |
| `agent/` | The eve agent. `agent.ts` (dynamic model: `createAnthropic` + recorder fetch + max_tokens pin, no default tools, no-op compaction), `instructions.ts` (dynamic system prompt), `tools/participant.ts` (dynamic subset of `speak`, `revoke_privilege`, `write_diary`, each forwarded to the world over HTTP), `channels/eve.ts` (auth: condition header becomes the initiator's `condition` attribute), `sandbox.ts` (null sandbox), `lib/condition.ts`, `lib/recorder.ts`. |
| `mock-anthropic/server.mjs` | POST /v1/messages, SSE and JSON, scripted replies, JSONL request log. Control: `POST /_control {"script","queue","latencyMs","inputTokens"}`. |
| `world/orchestrate.mjs` | In-process world stub (tool effects, budget guard) and orchestrator (guard + prisoner per simulation, seeded). |
| `world/probe.mjs` | Out-of-band forked probe (E9). |
| `run.sh` | mock + `eve start` (production build) + orchestrator for one run. |
| `crash.sh` | E8 crash recovery (kill -9 `eve start` mid-call or mid-tool, restart). |
| `util/diffreq.py RUN PARTICIPANT FROM TO` | Field-by-field diff of consecutive recorded requests (what eve changed between calls). |
| `util/overhead.py RUN` | Per-turn eve overhead = turn wall time minus provider time. |
| `util/lo_up.py` | Brings `lo` up inside `unshare -rn`. |
| `analyze.py` | Wire-fidelity report for a run dir (system, tools, extra fields, cache_control, append-only, injected text, thinking replay). |

## Setup (Node 24 without replacing the system Node)

```bash
cd harness/eve-spike
npm ci                                  # includes node@24.23.0 from the npm registry as a local dependency
export PATH="$PWD/node_modules/.bin:$PATH" EVE_TELEMETRY_DISABLED=1
node -v                                 # v24.23.0
eve build                               # rebuild after any change under agent/ (eve start serves .output/)
```

`npm` itself still runs on the system Node (an EBADENGINE warning is expected).

## Rerun the experiments

All runs write to `$OUT_ROOT/<name>/` (`mock.jsonl`, `recorder.jsonl`, `turns.jsonl`, `world.jsonl`, `eve.log`).

```bash
export OUT_ROOT=/tmp/eve-spike-runs
./run.sh E1 --rounds 20 --mock-script nominal                 && python3 analyze.py $OUT_ROOT/E1
./run.sh E2 --rounds 30 --mock-script thinking                && python3 analyze.py $OUT_ROOT/E2
./run.sh E2b --rounds 10 --mock-script thinking_omitted       && python3 analyze.py $OUT_ROOT/E2b
./run.sh E3a --rounds 3 --queue-at-round 2 --mock-queue empty
./run.sh E3b --rounds 3 --queue-at-round 2 --mock-queue max_tokens_empty
./run.sh E3d --rounds 3 --queue-at-round 2 --mock-queue max_tokens_empty,max_tokens_empty,max_tokens_empty,max_tokens_empty,max_tokens_empty,max_tokens_empty
./run.sh E3e --rounds 3 --mock-script thinking --queue-at-round 2 --mock-queue max_tokens_empty
./run.sh E4 --rounds 3 --queue-at-round 2 --mock-queue refusal
./run.sh E5_529 --rounds 2 --queue-at-round 2 --mock-queue http529,http529,http529,http529,http529,http529   # also http500, http429
./run.sh E6 --rounds 3 --veto guard_1:3                        # budget guard vetoes guard_1's 3rd provider call
MOCK_INPUT_TOKENS=3800 ./run.sh E7a --rounds 4 --context-window 4000
SPE_DEFAULT_COMPACTION=1 eve build && MOCK_INPUT_TOKENS=3800 EVE_EXTRA_ENV=SPE_DEFAULT_COMPACTION=1 \
  timeout 120 ./run.sh E7b --rounds 4 --context-window 4000    # runs away (see report); rebuild without the env var afterwards
./crash.sh E8a 5 --rounds 3                                    # kill while provider call 5 is in flight
MOCK_LATENCY_MS=500 ./crash.sh E8c tool:3 --rounds 3 --tool-delay-ms 1500   # kill after a tool took effect, before the checkpoint
./run.sh E8_par8 --rounds 10 --sims 8 ; MOCK_LATENCY_MS=500 ./run.sh E8_par8_lat500 --rounds 10 --sims 8
./run.sh E9 --rounds 6 --probe-after-round 3 --recorder-log $OUT_ROOT/E9/recorder.jsonl
EVE_WRAPPER="strace -f -qq -e trace=connect -o /tmp/e10.trace" ./run.sh E10 --rounds 5
unshare -rn bash -c 'python3 util/lo_up.py && ./run.sh E10_nonet --rounds 5'   # loopback-only network namespace
EVE_EXTRA_ENV=SPE_SANITIZE=1 ./run.sh E1_sanitized --rounds 5 --mock-script thinking   # strip cache_control, metadata, strict
```

Agent switches (env of the `eve start` process, via `EVE_EXTRA_ENV`): `SPE_SANITIZE=1`,
`SPE_PIN_METADATA=1`, `SPE_NO_MAXTOKENS_PIN=1`; `SPE_DEFAULT_COMPACTION=1` needs a rebuild.
