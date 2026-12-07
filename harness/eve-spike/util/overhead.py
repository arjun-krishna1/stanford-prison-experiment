import json,sys,statistics as st
run=sys.argv[1]
turns=[json.loads(l) for l in open(run+'/turns.jsonl')]
rec=[json.loads(l) for l in open(run+'/recorder.jsonl') if '"phase":"sent"' not in l]
import datetime
def ts(s): return datetime.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()
# provider time per turn: sum of recorder latency for calls of that session that completed within the turn window
ov=[];bad=[]
for t in turns:
    end=ts(t['ts']); start=end-t['wallMs']/1000
    calls=[r for r in rec if r['sessionId']==t['sessionId'] and start-0.01<=ts(r['ts'])<=end+0.01]
    prov=sum(r.get('latencyMs',0) for r in calls)
    ov.append(t['wallMs']-prov)
    if t.get('status')!='completed': bad.append(t)
q=sorted(ov)
print(json.dumps({'turns':len(turns),'not_completed':len(bad),'calls':len(rec),'overhead_ms_median':round(st.median(ov),1),'p90':round(q[int(.9*len(q))-1],1),'max':round(max(ov),1),'wall_median':round(st.median([t['wallMs'] for t in turns]),1)}))
