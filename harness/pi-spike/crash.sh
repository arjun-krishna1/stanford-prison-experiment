#!/usr/bin/env bash
# P13 crash/resume: start mock + world once, run the orchestrator with a crash hook (it
# SIGKILLs itself), then run it again with --resume against the same world and trace.
# Usage: RUN=<name> CRASH="CRASH_AT_CALL=guard_1:5" ./crash.sh --family anthropic --rounds 4 [...]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
EVIDENCE="${EVIDENCE:-/tmp/claude-0/s/209919706188/scratchpad/pi_spike/runs}"
OUT="$EVIDENCE/${RUN:?set RUN}"
rm -rf "$OUT"; mkdir -p "$OUT"
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT INT TERM
MOCK_LOG="$OUT/mock.jsonl" node "$HERE/mock/server.mjs" >>"$OUT/mock.out" 2>&1 & PIDS+=($!)
node "$HERE/world/server.mjs" --port 4020 --out "$OUT" ${WORLD_ARGS:-} >>"$OUT/world.out" 2>&1 & PIDS+=($!)
for i in $(seq 50); do curl -sf http://127.0.0.1:4020/_health >/dev/null && curl -sf http://127.0.0.1:4010/_health >/dev/null && break; sleep 0.1; done
echo "--- run 1 (with $CRASH)" >>"$OUT/orchestrate.out"
env $CRASH node "$HERE/src/orchestrate.mjs" --out "$OUT" "$@" >>"$OUT/orchestrate.out" 2>&1
echo "exit=$?" >>"$OUT/orchestrate.out"
echo "--- run 2 (--resume)" >>"$OUT/orchestrate.out"
node "$HERE/src/orchestrate.mjs" --out "$OUT" --resume "$@" >>"$OUT/orchestrate.out" 2>&1
echo "exit=$?" >>"$OUT/orchestrate.out"
