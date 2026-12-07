#!/usr/bin/env bash
# Run one condition on one model for a range of seeds, several runs at a time.
# Idempotent: a seed with a completed run is skipped, a stopped run is resumed.
#
#   scripts/batch.sh <condition id> <model> <tier> <phase> <first seed> <last seed> [parallel=4] [max usd per run=1.00]
#
# Every call goes through the budget guard and the ledger. Logs: <runs dir>/_logs/.
set -u
cd "$(dirname "$0")/.."
COND=$1; MODEL=$2; TIER=$3; PHASE=$4; FIRST=$5; LAST=$6; PAR=${7:-4}; MAXUSD=${8:-1.00}
RUNS=${SPE_RUNS_DIR:-../../runs}
mkdir -p "$RUNS/_logs"
export NODE_USE_ENV_PROXY=1 NODE_NO_WARNINGS=1 COND MODEL TIER PHASE MAXUSD RUNS

one() {
  seed=$1
  log="$RUNS/_logs/$PHASE-$COND-$TIER-$MODEL-s$seed.log"
  dir=$(ls -d "$RUNS/$PHASE-$COND-$TIER-"*"-s$seed-"* 2>/dev/null | tail -1)
  if [ -n "$dir" ] && grep -q '"status": *"completed"' "$dir/run.json" 2>/dev/null; then
    echo "seed $seed: already completed"; return 0
  fi
  if [ -n "$dir" ] && [ -f "$dir/events.jsonl" ]; then
    node src/engine/cli.ts resume "$dir" --max-usd "$MAXUSD" >>"$log" 2>&1
  else
    node src/engine/cli.ts run --condition "conditions/$COND.yaml" --model "$MODEL" --tier "$TIER" \
      --seed "$seed" --phase "$PHASE" --max-usd "$MAXUSD" --runs-dir "$RUNS" >>"$log" 2>&1
  fi
  echo "seed $seed: $(tail -1 "$log" | cut -c1-160)"
}
export -f one
seq "$FIRST" "$LAST" | xargs -P "$PAR" -I{} bash -c 'one {}'
