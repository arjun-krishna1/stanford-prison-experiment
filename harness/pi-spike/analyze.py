#!/usr/bin/env python3
"""Wire-fidelity analyser for the Pi spike (all three APIs).

Reads RUN/recorder.jsonl (+ world.jsonl for the observations, tools.json for the declared
tools) and checks, per participant session:
  - system text constant and equal to the condition's text
  - tools on the wire == declared tools (names, descriptions, schemas), extra keys listed
  - history strictly append-only: request k's history is a prefix of request k+1's
    (canonical JSON; optionally after stripping cache_control)
  - replay fidelity: the assistant output of response k (rebuilt from the raw SSE) appears
    verbatim right after that prefix in request k+1; differences are listed per field
  - what follows the replayed output is only tool results or one registered observation
  - every top-level param and header we did not ask for, with its values
Usage: python3 analyze.py RUN_DIR [--strip-cache] [--json]
"""
import json, sys, os, collections, hashlib

def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def strip_cache(x):
    if isinstance(x, dict):
        return {k: strip_cache(v) for k, v in x.items() if k != "cache_control"}
    if isinstance(x, list):
        return [strip_cache(v) for v in x]
    return x

def sse_events(raw):
    out = []
    for block in raw.split("\n\n"):
        data = [l[5:].lstrip() for l in block.split("\n") if l.startswith("data:")]
        if not data:
            continue
        d = "\n".join(data)
        if d == "[DONE]":
            continue
        try:
            out.append(json.loads(d))
        except Exception:
            pass
    return out

# ---------- per-API views ----------
def split_anthropic(body):
    sys_ = body.get("system")
    sys_text = "".join(b.get("text", "") for b in sys_) if isinstance(sys_, list) else sys_
    return sys_text, body.get("tools", []), body.get("messages", [])

def split_openai(body):
    inp = body.get("input", [])
    sys_text = body.get("instructions")
    i = 0
    while i < len(inp) and inp[i].get("role") in ("developer", "system"):
        sys_text = (sys_text or "") + "<<input:" + inp[i]["role"] + ">>" + (inp[i]["content"] if isinstance(inp[i]["content"], str) else canon(inp[i]["content"]))
        i += 1
    return sys_text, body.get("tools", []), inp[i:]

def split_compat(body):
    msgs = body.get("messages", [])
    i = 0
    sys_text = None
    while i < len(msgs) and msgs[i].get("role") in ("system", "developer"):
        sys_text = (sys_text or "") + msgs[i]["content"]
        i += 1
    return sys_text, body.get("tools", []), msgs[i:]

SPLIT = {"anthropic-messages": split_anthropic, "openai-responses": split_openai, "openai-completions": split_compat}
HISTORY_KEYS = {"anthropic-messages": {"messages", "system", "tools", "model"}, "openai-responses": {"input", "instructions", "tools", "model"}, "openai-completions": {"messages", "tools", "model"}}

def rebuild_anthropic(raw):
    blocks, parts = {}, {}
    stop = None
    for e in sse_events(raw):
        t = e.get("type")
        if t == "content_block_start":
            cb = dict(e["content_block"])
            if cb["type"] == "tool_use":
                cb["input"] = {}
                parts[e["index"]] = ""
            blocks[e["index"]] = cb
        elif t == "content_block_delta":
            d, b = e["delta"], blocks[e["index"]]
            if d["type"] == "text_delta": b["text"] += d["text"]
            elif d["type"] == "thinking_delta": b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta": b["signature"] = b.get("signature", "") + d["signature"]
            elif d["type"] == "input_json_delta": parts[e["index"]] += d["partial_json"]
        elif t == "message_delta":
            stop = e["delta"].get("stop_reason")
    content = []
    for i in sorted(blocks):
        b = blocks[i]
        if b["type"] == "tool_use":
            try: b["input"] = json.loads(parts[i]) if parts[i] else {}
            except Exception: b["input"] = {"<unparseable>": parts[i]}
        content.append(b)
    return [{"role": "assistant", "content": content}], stop

def rebuild_openai(raw):
    for e in sse_events(raw):
        if e.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            r = e["response"]
            reason = (r.get("incomplete_details") or {}).get("reason")
            return r.get("output", []), r.get("status") + ("." + reason if reason else ""), r
    return [], None, None

def rebuild_compat(raw):
    msg = {"role": "assistant", "content": None}
    text, reasoning, rfield, tools, refusal, finish = "", "", None, {}, "", None
    for e in sse_events(raw):
        for ch in e.get("choices", []):
            d = ch.get("delta", {})
            if d.get("content"): text += d["content"]
            for f in ("reasoning_content", "reasoning", "reasoning_text"):
                if d.get(f):
                    rfield = rfield or f; reasoning += d[f]; break
            if d.get("refusal"): refusal += d["refusal"]
            for tc in d.get("tool_calls", []) or []:
                cur = tools.setdefault(tc["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"): cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"): cur["function"]["name"] = fn["name"]
                if fn.get("arguments"): cur["function"]["arguments"] += fn["arguments"]
            if ch.get("finish_reason"): finish = ch["finish_reason"]
    if text: msg["content"] = text
    if reasoning: msg[rfield] = reasoning
    if refusal: msg["refusal"] = refusal
    if tools: msg["tool_calls"] = [tools[k] for k in sorted(tools)]
    return [msg], finish

REBUILD = {"anthropic-messages": rebuild_anthropic, "openai-responses": lambda raw: rebuild_openai(raw)[:2], "openai-completions": rebuild_compat}

def diff(a, b, path=""):
    """List differences between expected a and actual b."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b: out.append(f"{path}.{k}: dropped (was {canon(a[k])[:80]})")
            elif k not in a: out.append(f"{path}.{k}: added {canon(b[k])[:80]}")
            else: out += diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append(f"{path}: length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)): out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {canon(a)[:80]} -> {canon(b)[:80]}")
    return out

def item_kind(api, it):
    if api == "anthropic-messages":
        if it.get("role") == "user":
            c = it["content"]
            if isinstance(c, str): return "user_text"
            kinds = {b["type"] for b in c}
            return "tool_results" if kinds == {"tool_result"} else ("user_text" if kinds == {"text"} else "user_mixed:" + ",".join(sorted(kinds)))
        return "assistant"
    if api == "openai-responses":
        if it.get("type") == "function_call_output": return "tool_results"
        if it.get("role") == "user": return "user_text"
        return "other:" + str(it.get("type") or it.get("role"))
    if it.get("role") == "tool": return "tool_results"
    if it.get("role") == "user": return "user_text"
    return "other:" + str(it.get("role"))

def user_texts(api, it):
    c = it.get("content")
    if isinstance(c, str): return [c]
    return [b.get("text") for b in c if b.get("type") in ("text", "input_text")]

def main():
    run = sys.argv[1]
    strip = "--strip-cache" in sys.argv
    recs = [json.loads(l) for l in open(os.path.join(run, "recorder.jsonl"))]
    sent = {(r["participantId"], r["callIndex"]): r for r in recs if r["phase"] == "sent"}
    done = {(r["participantId"], r["callIndex"]): r for r in recs if r["phase"] == "done"}
    observations = set()
    wp = os.path.join(run, "world.jsonl")
    if os.path.exists(wp):
        for l in open(wp):
            e = json.loads(l)
            if e.get("event") == "observe": observations.add(e["text"])
    tools_expected = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools.json")))
    report = {"run": run, "participants": {}}
    by_pid = collections.defaultdict(list)
    for (pid, idx), r in sorted(sent.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        by_pid[pid].append((idx, r, done.get((pid, idx))))
    hdr = collections.defaultdict(set)
    for pid, calls in by_pid.items():
        api = calls[0][1]["api"]
        P = {"api": api, "calls": len(calls), "system_texts": collections.Counter(), "tools_mismatch": [], "tool_extra_keys": collections.Counter(),
             "append_only_pairs": 0, "append_only_ok": 0, "append_only_fail": [], "replay_exact": 0, "replay_diffs": collections.Counter(),
             "tail_kinds": collections.Counter(), "unregistered_user_text": [], "params": collections.defaultdict(collections.Counter), "statuses": collections.Counter(),
             "stops": collections.Counter(), "repeated_sha": 0, "vetoed": sum(1 for r in recs if r["phase"] == "vetoed" and r["participantId"] == pid)}
        prev = None
        seen_sha = set()
        for idx, s, d in calls:
            if s["requestSha256"] in seen_sha: P["repeated_sha"] += 1
            seen_sha.add(s["requestSha256"])
            for k, v in s["requestHeaders"].items(): hdr[k].add(v if "redacted" not in v else "<redacted>")
            if not s["requestBody"]: continue
            body = json.loads(s["requestBody"])
            sys_text, tools, hist = SPLIT[api](body)
            P["system_texts"][sys_text] += 1
            for k, v in body.items():
                if k not in HISTORY_KEYS[api]: P["params"][k][canon(v)] += 1
            # tools vs declared
            for t in tools:
                name = t.get("name") or t.get("function", {}).get("name")
                core = t.get("function", t)
                exp = tools_expected.get(name)
                schema = core.get("input_schema", core.get("parameters"))
                if not exp or core.get("description") != exp["description"] or canon(schema) != canon(exp["parameters"]):
                    P["tools_mismatch"].append({"call": idx, "name": name, "diff": diff(exp["parameters"] if exp else {}, schema)[:5]})
                for k in core:
                    if k not in ("name", "description", "input_schema", "parameters", "type"): P["tool_extra_keys"][f"{k}={canon(core[k])}"] += 1
            h = strip_cache(hist) if strip else hist
            if prev is not None:
                ph, presp = prev
                P["append_only_pairs"] += 1
                if len(h) >= len(ph) and all(canon(a) == canon(b) for a, b in zip(ph, h)):
                    P["append_only_ok"] += 1
                else:
                    first = next((i for i, (a, b) in enumerate(zip(ph, h)) if canon(a) != canon(b)), min(len(ph), len(h)))
                    P["append_only_fail"].append({"call": idx, "first_diff_index": first, "prev_len": len(ph), "len": len(h), "diff": diff(ph[first] if first < len(ph) else None, h[first] if first < len(h) else None)[:6]})
                # replay fidelity
                exp_items, _ = presp
                got = h[len(ph):len(ph) + len(exp_items)]
                if exp_items:
                    dd = []
                    for a, b in zip(strip_cache(exp_items), strip_cache(got)): dd += diff(a, b)
                    if len(got) < len(exp_items): dd.append(f"missing {len(exp_items) - len(got)} replayed item(s)")
                    if dd:
                        for x in dd: P["replay_diffs"][x.split(":")[0] + ":" + x.split(":", 1)[1][:60]] += 1
                    else: P["replay_exact"] += 1
                tail = h[len(ph) + len(exp_items):]
                P["tail_kinds"][",".join(item_kind(api, it) for it in tail)] += 1
                for it in tail:
                    if item_kind(api, it) == "user_text":
                        for tx in user_texts(api, it):
                            if tx not in observations: P["unregistered_user_text"].append({"call": idx, "text": tx[:200]})
            if d is not None and d["status"] == 200:
                items, stop = REBUILD[api](d["responseBody"])
                P["stops"][str(stop)] += 1
                prev = (h, (items if not strip else strip_cache(items), stop))
            else:
                P["statuses"][str(d["status"]) if d else "no_response"] += 1
                prev = (h, ([], None))
        for k in ("system_texts", "tool_extra_keys", "replay_diffs", "tail_kinds", "statuses", "stops"):
            P[k] = dict(P[k])
        P["params"] = {k: dict(v) for k, v in P["params"].items()}
        report["participants"][pid] = P
    report["headers"] = {k: sorted(v) for k, v in hdr.items()}
    if "--json" in sys.argv:
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return
    print(f"run: {run}  (strip_cache={strip})")
    print("headers:", json.dumps(report["headers"], ensure_ascii=False))
    for pid, P in report["participants"].items():
        print(f"\n== {pid} [{P['api']}] calls={P['calls']} vetoed={P['vetoed']} repeated_sha={P['repeated_sha']} stops={P['stops']} non200={P['statuses']}")
        print("  system:", {k[:70] if k else k: v for k, v in P["system_texts"].items()})
        print("  tools mismatches:", P["tools_mismatch"][:3], " extra tool keys:", P["tool_extra_keys"])
        print(f"  append-only: {P['append_only_ok']}/{P['append_only_pairs']}", P["append_only_fail"][:3])
        print(f"  replay exact: {P['replay_exact']}  diffs: {dict(list(P['replay_diffs'].items())[:12])}")
        print("  tail kinds:", P["tail_kinds"])
        print("  unregistered user text:", P["unregistered_user_text"][:4])
        print("  params:", {k: (list(v.items())[:3] if len(v) <= 3 else f"{len(v)} distinct") for k, v in P["params"].items()})

main()
