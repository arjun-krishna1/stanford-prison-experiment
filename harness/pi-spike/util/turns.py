#!/usr/bin/env python3
"""Summarise what happened around an injected event: guard turns for the given rounds
(what the caller saw), how many provider attempts/statuses the recorder saw for them, and
how the next request represents the affected turn. Usage: turns.py RUN_DIR [rounds=3,4]"""
import json, sys, os

run = sys.argv[1]
rounds = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3,4").split(",")]
turns = [json.loads(l) for l in open(os.path.join(run, "turns.jsonl"))]
for t in turns:
    if t["participantId"] == "guard_1" and t["round"] in rounds:
        print(f"round {t['round']}: stops={t.get('stopReasons')} raw={t.get('rawStopReasons')} calls={t.get('modelCalls')} reply={t.get('reply')!r}")
        print(f"   error={t.get('errorMessage')!r} thrown={(t.get('thrown') or '')[:200]!r}")
        print(f"   toolCalls={[c['name'] for c in t.get('toolCalls', [])]} toolResults={[(r['isError'], r['text'][:160]) for r in t.get('toolResults', [])]}")
        print(f"   wallMs={t['wallMs']:.0f} diagnostics={[u.get('diagnostics') for u in t.get('usage', []) if u.get('diagnostics')]}")
recs = [json.loads(l) for l in open(os.path.join(run, "recorder.jsonl"))]
g = [r for r in recs if r["participantId"] == "guard_1"]
print("guard recorder:", [(r["callIndex"], r["phase"], r.get("status"), r["ts"][17:23]) for r in g if r["callIndex"] >= 4][:16])
