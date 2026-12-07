#!/usr/bin/env bash
# Run one spike experiment: mock Anthropic + `eve start` (production build) + orchestrator.
# Usage: ./run.sh <run-name> [orchestrator args...]
# Env:   OUT_ROOT   where run dirs go (default /tmp/eve-spike-runs)
#        MOCK_SCRIPT, MOCK_LATENCY_MS, MOCK_INPUT_TOKENS   passed to the mock
#        FRESH=1    wipe eve's local workflow data first (default 1)
#        EVE_EXTRA_ENV  extra "K=V K2=V2" for the eve process (e.g. SPE_DEFAULT_COMPACTION=1)
#        BUILD=1    run `eve build` first
#        EVE_WRAPPER  command prefix for eve start (e.g. "strace -f -e trace=connect -o FILE")
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
export PATH="$HERE/node_modules/.bin:$PATH"   # node 24 from the `node` npm package
export EVE_TELEMETRY_DISABLED=1
NAME="$1"; shift
OUT="${OUT_ROOT:-/tmp/eve-spike-runs}/$NAME"
rm -rf "$OUT"; mkdir -p "$OUT"
[ "${FRESH:-1}" = "1" ] && rm -rf "$HERE/.eve/.workflow-data" "$HERE/.workflow-data"
[ "${BUILD:-0}" = "1" ] && eve build >"$OUT/build.log" 2>&1

MOCK_LOG="$OUT/mock.jsonl" MOCK_SCRIPT="${MOCK_SCRIPT:-nominal}" MOCK_LATENCY_MS="${MOCK_LATENCY_MS:-0}" \
  node mock-anthropic/server.mjs >"$OUT/mock.log" 2>&1 &
MOCK_PID=$!
env SPE_ANTHROPIC_API_KEY=sk-ant-dummy-spike SPE_ANTHROPIC_BASE_URL=http://127.0.0.1:4010/v1 \
  SPE_RECORDER_LOG="$OUT/recorder.jsonl" SPE_WORLD_URL=http://127.0.0.1:4020 SPE_BUDGET_URL=http://127.0.0.1:4020/budget \
  ${EVE_EXTRA_ENV:-} ${EVE_WRAPPER:-} eve start --host 127.0.0.1 --port 4030 --no-schedules >"$OUT/eve.log" 2>&1 &
EVE_PID=$!
echo "$EVE_PID" >"$OUT/eve.pid"
trap 'pkill -P $EVE_PID 2>/dev/null; kill $EVE_PID $MOCK_PID 2>/dev/null; pkill -f "eve start --host 127.0.0.1 --port 4030" 2>/dev/null || true' EXIT
for i in $(seq 1 120); do curl -sf http://127.0.0.1:4030/eve/v1/health >/dev/null 2>&1 && break; sleep 0.5; done
node world/orchestrate.mjs --out "$OUT" "$@" | tee "$OUT/orchestrator.out"
sleep 1  # let the recorder flush tee'd bodies
echo "run dir: $OUT"
