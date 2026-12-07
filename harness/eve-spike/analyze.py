#!/usr/bin/env python3
"""Analyse a spike run directory (recorder.jsonl + mock.jsonl + turns.jsonl).

python3 analyze.py RUN_DIR            -> wire-fidelity report (E1/E2 style)
Checks, per session and per request:
  - system blocks and their text; extra blocks
  - tools: names, keys beyond name/description/input_schema
  - top-level keys beyond what we asked for
  - every cache_control location
  - messages append-only vs the previous request of the same session
    (canonical JSON; raw and with cache_control stripped)
  - framework-injected user text (anything we did not send as an observation)
  - thinking replay: thinking/signature from response k reappear unchanged in request k+1
"""
import json, sys, collections, hashlib

RUN = sys.argv[1]
ASKED_TOP = {"model", "max_tokens", "system", "messages", "tools", "tool_choice", "thinking", "output_config"}
TOOL_KEYS = {"name", "description", "input_schema"}


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def strip_cc(x):
    if isinstance(x, dict):
        return {k: strip_cc(v) for k, v in x.items() if k != "cache_control"}
    if isinstance(x, list):
        return [strip_cc(v) for v in x]
    return x


def cc_paths(x, path=""):
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "cache_control":
                out.append(path)
            else:
                out += cc_paths(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += cc_paths(v, f"{path}[{i}]")
    return out


def parse_sse(raw):
    """Reassemble the assistant message from raw SSE bytes."""
    blocks, msg = {}, {}
    for chunk in raw.split("\n\n"):
        data = [l[6:] for l in chunk.split("\n") if l.startswith("data: ")]
        if not data:
            continue
        ev = json.loads(data[0])
        t = ev.get("type")
        if t == "message_start":
            msg = ev["message"]
        elif t == "content_block_start":
            b = dict(ev["content_block"])
            if b["type"] == "tool_use":
                b["_json"] = ""
            blocks[ev["index"]] = b
        elif t == "content_block_delta":
            d, b = ev["delta"], blocks[ev["index"]]
            if d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"] += d["signature"]
            elif d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "input_json_delta":
                b["_json"] += d["partial_json"]
        elif t == "message_delta":
            msg["stop_reason"] = ev["delta"].get("stop_reason")
            msg["usage_final"] = ev.get("usage")
    content = []
    for i in sorted(blocks):
        b = blocks[i]
        if b["type"] == "tool_use":
            b["input"] = json.loads(b.pop("_json") or "{}")
        content.append(b)
    msg["content"] = content
    return msg


def load(name):
    try:
        return [json.loads(l) for l in open(f"{RUN}/{name}")]
    except FileNotFoundError:
        return []


rec = [r for r in load("recorder.jsonl") if "requestBody" in r and r.get("phase") != "sent"]
turns = load("turns.jsonl")
observations = {t["observation"] for t in turns}
by_sess = collections.defaultdict(list)
for r in rec:
    by_sess[r["sessionId"]].append(r)

report = collections.Counter()
examples = {}
header_sets = collections.Counter()
extra_top = collections.Counter()
cc_counter = collections.Counter()
max_tokens = collections.Counter()
injected_texts = collections.Counter()
system_texts = collections.Counter()
tool_extra_keys = collections.Counter()
tool_sets = collections.Counter()
thinking_checks = collections.Counter()

for sid, calls in by_sess.items():
    calls.sort(key=lambda r: r["callIndex"])
    prev_body, prev_resp = None, None
    for r in calls:
        if r.get("vetoed"):
            continue
        b = json.loads(r["requestBody"])
        header_sets[canon({k: v for k, v in r["requestHeaders"].items()})] += 1
        for k in b:
            if k not in ASKED_TOP:
                extra_top[f"{k}={canon(b[k])[:80]}"] += 1
        max_tokens[b.get("max_tokens")] += 1
        sysblocks = b.get("system")
        if isinstance(sysblocks, str):
            sysblocks = [{"type": "text", "text": sysblocks}]
        system_texts[(r["participantId"].split("_")[0], len(sysblocks or []), canon(strip_cc(sysblocks)))] += 1
        tools = b.get("tools", [])
        tool_sets[(r["participantId"].split("_")[0], tuple(t["name"] for t in tools))] += 1
        for t in tools:
            for k in t:
                if k not in TOOL_KEYS:
                    tool_extra_keys[f"{k}={canon(t[k])}"] += 1
        for p in cc_paths(b):
            # normalise message indices relative to the end
            if p.startswith(".messages["):
                i = int(p[len(".messages["):].split("]")[0])
                p = f".messages[-{len(b['messages']) - i}]" + p.split("]", 1)[1]
            if p.startswith(".tools["):
                i = int(p[len(".tools["):].split("]")[0])
                p = f".tools[-{len(b['tools']) - i}]" + p.split("]", 1)[1]
            cc_counter[p] += 1
        # injected user text
        for m in b["messages"]:
            if m["role"] != "user":
                continue
            parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            for p in parts:
                if p["type"] == "text" and p["text"] not in observations:
                    injected_texts[p["text"]] += 1
        # append-only
        if prev_body is not None:
            pm, cm = prev_body["messages"], b["messages"]
            raw_ok = len(cm) >= len(pm) and all(canon(pm[i]) == canon(cm[i]) for i in range(len(pm)))
            s_ok = len(cm) >= len(pm) and all(canon(strip_cc(pm[i])) == canon(strip_cc(cm[i])) for i in range(len(pm)))
            report["pairs"] += 1
            report["append_only_raw"] += raw_ok
            report["append_only_without_cache_control"] += s_ok
            if not s_ok and "first_violation" not in examples:
                for i in range(min(len(pm), len(cm))):
                    if canon(strip_cc(pm[i])) != canon(strip_cc(cm[i])):
                        examples["first_violation"] = {"session": sid, "callIndex": r["callIndex"], "index": i, "prev": pm[i], "cur": cm[i]}
                        break
                else:
                    examples["first_violation"] = {"session": sid, "callIndex": r["callIndex"], "prev_len": len(pm), "cur_len": len(cm)}
            # system/tools stable
            report["system_stable"] += canon(strip_cc(prev_body.get("system"))) == canon(strip_cc(b.get("system")))
            report["tools_stable"] += canon(strip_cc(prev_body.get("tools"))) == canon(strip_cc(b.get("tools")))
            # thinking replay: the assistant message right after prev messages
            if prev_resp is not None and prev_resp.get("content"):
                want = [blk for blk in prev_resp["content"] if blk["type"] in ("thinking", "redacted_thinking")]
                if want and len(cm) > len(pm):
                    got_msg = cm[len(pm)]
                    got = [blk for blk in got_msg.get("content", []) if isinstance(blk, dict) and blk.get("type") in ("thinking", "redacted_thinking")]
                    same = [canon({"t": w.get("thinking"), "s": w.get("signature")}) for w in want] == [canon({"t": g.get("thinking"), "s": g.get("signature")}) for g in got]
                    pos_ok = got_msg.get("content", [{}])[0].get("type") == "thinking"
                    thinking_checks["replayed_identical"] += same
                    thinking_checks["first_block_position"] += pos_ok
                    thinking_checks["checked"] += 1
                    if not same and "thinking_mismatch" not in examples:
                        examples["thinking_mismatch"] = {"want": want, "got": got_msg}
        prev_body = b
        prev_resp = parse_sse(r.get("responseBody", "")) if r.get("responseBody", "").startswith("event:") else None

# replay check across the whole history: every thinking block ever returned for a session
# must appear in the session's last request, byte-identical
whole = collections.Counter()
for sid, calls in by_sess.items():
    calls = [c for c in calls if not c.get("vetoed") and c.get("responseBody", "").startswith("event:")]
    if not calls:
        continue
    emitted = []
    for c in calls[:-1]:
        emitted += [(blk["thinking"], blk["signature"]) for blk in parse_sse(c["responseBody"])["content"] if blk["type"] == "thinking"]
    last = json.loads(calls[-1]["requestBody"])
    sent = [(blk.get("thinking"), blk.get("signature")) for m in last["messages"] if m["role"] == "assistant" for blk in m["content"] if isinstance(blk, dict) and blk.get("type") == "thinking"]
    whole["sessions"] += 1
    whole["emitted"] += len(emitted)
    whole["present_in_last_request_in_order"] += sent == emitted

out = {
    "run": RUN,
    "sessions": len(by_sess),
    "requests": len(rec),
    "pairs_checked": dict(report),
    "headers_variants": {k: v for k, v in header_sets.items()},
    "extra_top_level_fields": dict(extra_top),
    "max_tokens_values": {str(k): v for k, v in max_tokens.items()},
    "cache_control_locations": dict(cc_counter),
    "system_variants": [{"role": k[0], "blocks": k[1], "system": json.loads(k[2]), "n": v} for k, v in system_texts.items()],
    "tool_sets": [{"role": k[0], "tools": k[1], "n": v} for k, v in tool_sets.items()],
    "tool_extra_keys": dict(tool_extra_keys),
    "framework_injected_user_text": dict(injected_texts),
    "thinking_next_request": dict(thinking_checks),
    "thinking_whole_history": dict(whole),
    "examples": examples,
}
print(json.dumps(out, indent=1, ensure_ascii=False))
