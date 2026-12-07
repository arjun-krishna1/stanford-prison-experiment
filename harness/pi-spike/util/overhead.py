#!/usr/bin/env python3
"""Per-turn runtime overhead = turn wall time minus provider time (sum of recorder latencyMs
for the turn's calls). Includes Pi's loop, the recorder, and the local world tool call.
Usage: overhead.py RUN_DIR"""
import json, sys, os, statistics, collections

run = sys.argv[1]
turns = [json.loads(l) for l in open(os.path.join(run, "turns.jsonl"))]
done = collections.defaultdict(list)
for l in open(os.path.join(run, "recorder.jsonl")):
    e = json.loads(l)
    if e["phase"] == "done": done[e["participantId"]].append(e)
for v in done.values(): v.sort(key=lambda e: e["callIndex"])
pos = collections.Counter()
ov, errs = [], 0
for t in sorted(turns, key=lambda t: (t["participantId"], t["round"])):
    n = t.get("modelCalls") or 0
    calls = done[t["participantId"]][pos[t["participantId"]]: pos[t["participantId"]] + n]
    pos[t["participantId"]] += n
    if t.get("errorMessage") or t.get("thrown"): errs += 1
    ov.append(t["wallMs"] - sum(c["latencyMs"] for c in calls))
ov.sort()
q = lambda p: ov[min(len(ov) - 1, int(p * len(ov)))]
print(json.dumps({"run": os.path.basename(run), "turns": len(turns), "errors": errs, "overhead_ms_median": round(statistics.median(ov), 1), "p90": round(q(0.9), 1), "max": round(ov[-1], 1)}))
