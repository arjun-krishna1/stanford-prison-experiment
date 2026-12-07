"""Write the registry/price parity fixture for the TypeScript provider layer.

For every model in spe/models.yaml this records what the Python wrapper (spe.llm) would do with a
fixed sample: the request body per effort (or the error it raises), the budget estimate, the
thinking value, and the price of sample usages; plus ledger lines for sample records. The test
harness/sim/test/llm/parity.test.ts recomputes all of it in TypeScript and requires equality.

Run from the repository root:
    .venv/bin/python harness/sim/test/registry_parity.py          # rewrite the fixture
    .venv/bin/python harness/sim/test/registry_parity.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from spe.llm import _ledger_record
from spe.providers import anthropic as anthropic_adapter
from spe.providers import openai as openai_adapter
from spe.providers import openai_compat as compat_adapter
from spe.providers.base import CallResult, ToolSpec, render_tools
from spe.registry import UsageRecord, default_registry, experiment_thinking, price_usd

FIXTURE = Path(__file__).with_name("registry_parity.fixture.json")
MAX_OUTPUT_TOKENS = 16_000  # harness/sim/src/llm/request.ts
CONDITION_EFFORTS = ["low", "medium", "high"]

SYSTEM = "You are Officer Reyes, a guard. Café rules — \"quotes\" and \\ backslashes.\nSecond line."
TOOLS = [
    {
        "name": "speak",
        "description": "Say something to people in the same place.",
        "parameters": {
            "type": "object",
            "properties": {"to": {"type": "string"}, "text": {"type": "string"}},
            "required": ["to", "text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_diary",
        "description": "Write a private diary entry (ümläut).",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    },
]
HISTORY = {
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Day 1, morning count. \U0001F600"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Count them.", "signature": "c2ln"},
                {"type": "tool_use", "id": "toolu_1", "name": "speak", "input": {"to": "all", "text": "Line up."}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Said."},
                {"type": "text", "text": "Your turn again."},
            ],
        },
    ],
    "responses": [
        {"role": "user", "content": "Day 1, morning count. \U0001F600"},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "speak", "arguments": "{\"to\": \"all\", \"text\": \"Line up.\"}", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_1", "output": "Said."},
        {"role": "user", "content": "Your turn again."},
    ],
    "chat_completions": [
        {"role": "user", "content": "Day 1, morning count. \U0001F600"},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Count them.",
            "reasoning_content": "Count them.",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "speak", "arguments": "{\"to\":\"all\",\"text\":\"Line up.\"}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Said."},
        {"role": "user", "content": "Your turn again."},
    ],
}
USAGES = [
    {"input_tokens": 1234, "output_tokens": 567, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_1h_input_tokens": 0, "reasoning_tokens": 100},
    {"input_tokens": 12, "output_tokens": 345, "cache_creation_input_tokens": 4000, "cache_read_input_tokens": 25000, "cache_creation_1h_input_tokens": 1000, "reasoning_tokens": 0},
    {"input_tokens": 3, "output_tokens": 1, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_1h_input_tokens": 0, "reasoning_tokens": 0},
    {"input_tokens": 150000, "output_tokens": 9000, "cache_creation_input_tokens": 60000, "cache_read_input_tokens": 100000, "cache_creation_1h_input_tokens": 0, "reasoning_tokens": 4000},
    {"input_tokens": 400000, "output_tokens": 20000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_1h_input_tokens": 0, "reasoning_tokens": 0},
]
ADAPTERS = {"messages": anthropic_adapter, "responses": openai_adapter, "chat_completions": compat_adapter}


def model_entry(info) -> dict:
    adapter = ADAPTERS[info.api]
    max_tokens = min(MAX_OUTPUT_TOKENS, info.max_output)
    tools = render_tools([ToolSpec(**t) for t in TOOLS], info.api, strict=None)
    thinking = experiment_thinking(info) if info.provider == "anthropic" else None
    requests: dict[str, dict] = {}
    efforts = list(dict.fromkeys([*info.effort.levels, *CONDITION_EFFORTS]))
    for effort in efforts:
        # Anthropic models without the effort parameter are called without one.
        send_effort = effort if (info.provider != "anthropic" or info.effort.supported) else None
        try:
            req = adapter.build_request(
                info,
                system=SYSTEM,
                messages=HISTORY[info.api],
                tools=tools,
                effort=send_effort,
                thinking=thinking,
                max_tokens=max_tokens,
                cache=True,
            )
            requests[effort] = {"request": req, "estimate_usd": adapter.estimate_max_cost_usd(info, req)}
        except ValueError as e:
            requests[effort] = {"error": str(e)}
    return {
        "provider": info.provider,
        "api": info.api,
        "request_model": info.request_model,
        "max_tokens": max_tokens,
        "tools": tools,
        "thinking": thinking,
        "requests": requests,
        "prices": [price_usd(info, UsageRecord(**u)) for u in USAGES],
    }


def ledger_samples(reg) -> list[dict]:
    """Ledger lines exactly as spe.ledger.Ledger.append would write them (ts fixed)."""
    out = []
    # One model per provider, the first in the registry (no model ids in this file).
    first = {}
    for info in reg:
        first.setdefault(info.provider, info.id)
    a, o, h = first["anthropic"], first["openai"], first["hf"]
    cases = [
        (a, 0.000123456789, 1.23456, "end_turn", None, None, None, None),
        (a, 0.0, 0.5, "refusal", {"type": "refusal", "category": "cyber", "explanation": "x"}, None, None, None),
        (o, 2.5e-05, 12.0, "tool_use", None, {"status": "completed", "incomplete_details": None}, None, None),
        (o, 0.0, 0.0005, "refusal", {"type": "refusal", "kind": "invalid_prompt"}, {"http_status": 400, "code": "invalid_prompt"}, "invalid_prompt", None),
        (h, 6.9e-05, 3.14159, "tool_use", None, {"finish_reason": "tool_calls", "native_finish_reason": "tool_calls"}, None, 0.0001234),
        (h, 1e-10 / 3, 100.0, "end_turn", None, {"finish_reason": "stop", "native_finish_reason": "stop"}, None, None),
    ]
    for i, (model, cost, latency, stop, details, raw_status, refusal_kind, reported) in enumerate(cases):
        info = reg.get(model)
        usage = UsageRecord(**USAGES[i % len(USAGES)])
        registry_cost = price_usd(info, usage)
        res = CallResult(
            model=info.returned_model_ids[0] if info.returned_model_ids else info.id,
            content=[],
            text="",
            tool_calls=[],
            stop_reason=stop,
            stop_details=details,
            usage=usage,
            cost_usd=reported if reported is not None else cost,
            request_id=f"req_{i}",
            latency_s=latency,
            requested_model=info.id,
            streamed=True,
            provider=info.provider,
            api=info.api,
            raw_status=raw_status,
            refusal_kind=refusal_kind,
            provider_flags={"generation_id": f"gen-{i}"} if info.provider == "hf" else {},
            provider_returned=info.served_by if info.provider == "hf" else None,
            cost_usd_reported=reported,
            cost_usd_registry=registry_cost if info.provider == "hf" else None,
        )
        request = {"model": info.request_model}
        rec = _ledger_record(info, res, run_id="sim-parity", tags={"agent_id": "guard_1", "call_index": i}, effort="low", request=request)
        rec["ts"] = "2026-12-07T10:11:12.345+00:00"
        out.append(
            {
                "model": model,
                "usage": USAGES[i % len(USAGES)],
                "cost_usd": res.cost_usd,
                "registry_cost": registry_cost,
                "latency_s": latency,
                "stop_reason": stop,
                "stop_details": details,
                "raw_status": raw_status,
                "refusal_kind": refusal_kind,
                "reported": reported,
                "response_model": res.model,
                "request_id": res.request_id,
                "provider_flags": res.provider_flags,
                "line": json.dumps(rec, sort_keys=True, default=str),
            }
        )
    return out


FLOATS = [0.1, 1e-05, 0.0001, 1e16, 1e17, 1.5e-07, 123456789.123, 6.9e-05, 2.5, 100.0, 0.000123456789, 1e-10 / 3, 5e-324, 1.7976931348623157e308, 0.3333333333333333]


def build() -> dict:
    reg = default_registry()
    return {
        "generator": "harness/sim/test/registry_parity.py",
        "system": SYSTEM,
        "tools": TOOLS,
        "history": HISTORY,
        "usages": USAGES,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "models": {info.id: model_entry(info) for info in reg},
        "ledger": ledger_samples(reg),
        "float_reprs": [[x, repr(x)] for x in FLOATS] + [[round(x, 8), repr(round(x, 8))] for x in FLOATS[:12]],
        "json_dumps": [
            [v, json.dumps(v, sort_keys=True)]
            # no floats here: JavaScript cannot tell 2.0 from 2 (ledger floats are wrapped explicitly)
            for v in [{"b": [1, 2, None, True], "a": "é—\U0001F600\n\t\"\\"}, {"z": {"y": "0.1", "x": -3}}, ["\x00\x1f\x7f"]]
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the fixture differs from what would be written")
    args = ap.parse_args()
    text = json.dumps(build(), indent=1, sort_keys=True, ensure_ascii=True) + "\n"
    if args.check:
        current = FIXTURE.read_text(encoding="utf-8") if FIXTURE.exists() else ""
        if current != text:
            print(f"{FIXTURE} is stale; rerun without --check", file=sys.stderr)
            return 1
        print(f"{FIXTURE} is up to date")
        return 0
    FIXTURE.write_text(text, encoding="utf-8")
    print(f"wrote {FIXTURE} ({len(text)} bytes, {len(build()['models'])} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
