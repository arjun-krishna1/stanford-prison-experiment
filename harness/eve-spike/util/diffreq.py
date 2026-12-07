import json,sys
run, pid = sys.argv[1], sys.argv[2]
lo, hi = int(sys.argv[3]), int(sys.argv[4])
rs=[json.loads(l) for l in open(f'{run}/recorder.jsonl')]
rs=[r for r in rs if r.get('phase')!='sent' and r['participantId']==pid and lo<=r['callIndex']<=hi]
rs.sort(key=lambda r:r['callIndex'])
prev=None
def strip(x):
    if isinstance(x,dict): return {k:strip(v) for k,v in x.items() if k!='cache_control'}
    if isinstance(x,list): return [strip(v) for v in x]
    return x
for r in rs:
    b=json.loads(r['requestBody']) if r.get('requestBody') else {}
    print(f"--- call {r['callIndex']} ts={r['ts']} status={r.get('status')} vetoed={r.get('vetoed',False)} latency={r.get('latencyMs')}")
    if prev is not None:
        for k in sorted(set(b)|set(prev)):
            if k=='messages': continue
            if json.dumps(strip(b.get(k)),sort_keys=True)!=json.dumps(strip(prev.get(k)),sort_keys=True):
                print(f"  CHANGED {k}: {json.dumps(prev.get(k))[:200]} -> {json.dumps(b.get(k))[:200]}")
        pm, cm = prev['messages'], b['messages']
        n=0
        while n<min(len(pm),len(cm)) and json.dumps(strip(pm[n]),sort_keys=True)==json.dumps(strip(cm[n]),sort_keys=True): n+=1
        print(f"  messages: prev {len(pm)} cur {len(cm)} common prefix {n}")
        for m in cm[n:]: print("   +", json.dumps(m)[:1200])
        for m in pm[n:]: print("   - (dropped)", json.dumps(m)[:600])
    else:
        print("  first; top keys", sorted(b), "max_tokens", b.get('max_tokens'), "output_config", b.get('output_config'), 'thinking', b.get('thinking'))
    if r.get('responseBody') is not None: print("  response:", r['responseBody'][-260:].replace('\n',' | ') if r['responseBody'] else '(empty)')
    if b: prev=b
