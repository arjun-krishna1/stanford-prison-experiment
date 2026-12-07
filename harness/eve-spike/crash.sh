#!/usr/bin/env bash
# E8a crash recovery: kill -9 `eve start` while a provider call is in flight, restart it,
# and let the orchestrator's pending turn finish.
# Usage: ./crash.sh <run-name> <N | tool:N> [orchestrator args...]
#   N       kill 0.5 s after the mock received provider call N (call in flight; mock latency 3 s)
#   tool:N  kill as soon as the world stub has executed tool call N
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
export PATH="$HERE/node_modules/.bin:$PATH" EVE_TELEMETRY_DISABLED=1
NAME="$1"; KILL_AT="$2"; shift 2
OUT="${OUT_ROOT:-/tmp/eve-spike-runs}/$NAME"; rm -rf "$OUT"; mkdir -p "$OUT"
rm -rf "$HERE/.eve/.workflow-data"
MOCK_LOG="$OUT/mock.jsonl" MOCK_LATENCY_MS="${MOCK_LATENCY_MS:-3000}" node mock-anthropic/server.mjs >"$OUT/mock.log" 2>&1 &
MOCK_PID=$!
start_eve() {
  setsid env SPE_ANTHROPIC_API_KEY=sk-ant-dummy-spike SPE_ANTHROPIC_BASE_URL=http://127.0.0.1:4010/v1 \
    SPE_RECORDER_LOG="$OUT/recorder.jsonl" SPE_WORLD_URL=http://127.0.0.1:4020 SPE_BUDGET_URL=http://127.0.0.1:4020/budget \
    eve start --host 127.0.0.1 --port 4030 --no-schedules >>"$OUT/eve.log" 2>&1 &
  EVE_PID=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:4030/eve/v1/health >/dev/null 2>&1 && break; sleep 0.25; done
}
start_eve
trap 'kill -- -$EVE_PID 2>/dev/null; kill $MOCK_PID 2>/dev/null || true' EXIT
node world/orchestrate.mjs --out "$OUT" "$@" >"$OUT/orchestrator.out" 2>&1 &
ORCH=$!
if [[ "$KILL_AT" == tool:* ]]; then
  # kill right after the world executed the Nth tool call (before eve can checkpoint the step)
  N="${KILL_AT#tool:}"
  until [ "$(grep -c '"event":"tool_call"' "$OUT/world.jsonl" 2>/dev/null || echo 0)" -ge "$N" ]; do sleep 0.005; done
  echo "$(date -u +%FT%T.%3NZ) KILL -9 eve (pgid $EVE_PID) right after world tool call $N" | tee -a "$OUT/crash.log"
else
  until [ "$(wc -l <"$OUT/mock.jsonl" 2>/dev/null || echo 0)" -ge "$KILL_AT" ]; do sleep 0.05; done
  sleep 0.5
  echo "$(date -u +%FT%T.%3NZ) KILL -9 eve (pgid $EVE_PID) with mock call $KILL_AT in flight" | tee -a "$OUT/crash.log"
fi
kill -9 -- -"$EVE_PID" || true
sleep 2
echo "$(date -u +%FT%T.%3NZ) restarting eve" | tee -a "$OUT/crash.log"
start_eve
wait $ORCH || true
cat "$OUT/orchestrator.out"; sleep 1; echo "run dir: $OUT"
