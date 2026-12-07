#!/usr/bin/env bash
# Run one experiment: start the mock (unless LIVE=1) and the world stub, run the orchestrator,
# stop both. Usage: RUN=<name> [EVIDENCE=dir] [WORLD_ARGS="--veto guard_1:3"] ./run.sh <orchestrator args...>
# Evidence goes to $EVIDENCE/$RUN (default: the scratchpad runs dir).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
EVIDENCE="${EVIDENCE:-/tmp/claude-0/s/209919706188/scratchpad/pi_spike/runs}"
OUT="$EVIDENCE/${RUN:?set RUN}"
[ "${KEEP:-0}" = 1 ] || rm -rf "$OUT"
mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT INT TERM
if [ "${LIVE:-0}" != 1 ]; then
  MOCK_LOG="$OUT/mock.jsonl" MOCK_PORT=4010 node "$HERE/mock/server.mjs" >>"$OUT/mock.out" 2>&1 & PIDS+=($!)
fi
node "$HERE/world/server.mjs" --port 4020 --out "$OUT" ${WORLD_ARGS:-} >>"$OUT/world.out" 2>&1 & PIDS+=($!)
for i in $(seq 50); do curl -sf http://127.0.0.1:4020/_health >/dev/null && { [ "${LIVE:-0}" = 1 ] || curl -sf http://127.0.0.1:4010/_health >/dev/null; } && break; sleep 0.1; done
${WRAP:-} node "$HERE/src/orchestrate.mjs" --out "$OUT" "$@" 2>&1 | tee -a "$OUT/orchestrate.out"
echo "exit=${PIPESTATUS[0]}" >>"$OUT/orchestrate.out"
