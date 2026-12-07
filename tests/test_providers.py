"""Offline tests for the OpenAI (Responses) and hf (chat completions) adapters, the neutral tool
and history helpers, per-provider budgets, and schema 1.1 traces.

Fixtures in tests/fixtures/ are real request/response bodies captured on 2026-12-07 (OpenAI:
api.openai.com; hf: router.huggingface.co pinned to DeepInfra). Headers were not kept. Refusal and
content-filter bodies are synthetic (no live example), built from the documented shapes.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from spe import llm
from spe.errors import ModelMismatchError
from spe.ledger import BudgetConfigError, BudgetExceeded, BudgetGuard, Ledger
from spe.providers import History, HistoryModelError, ToolSpec, render_tool, tool_results_items
from spe.providers import openai as oa
from spe.providers import openai_compat as oc
from spe.providers.base import model_matches
from spe.registry import (
    REGISTRY_PATH,
    RegistryError,
    UsageRecord,
    default_registry,
    parse_registry,
    price_usd,
)

FIX = Path(__file__).parent / "fixtures"
REG = default_registry()
LUNA = REG.get("gpt-6-luna")
SOL = REG.get("gpt-6.2-sol")
QWEN = REG.get("Qwen/Qwen3.8-27B")
DSV4 = REG.get("deepseek-ai/DeepSeek-V4-Flash-0731")
SAMPLING = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "seed"}


def fixture(name: str) -> dict:
    return json.loads((FIX / name).read_text())


class _Raw:
    def __init__(self, body: dict, request_id: str = "req_fake"):
        self.text = json.dumps(body)
        self.headers = {"x-request-id": request_id}


class FakeOpenAI:
    """Mimics client.responses / client.chat.completions .with_raw_response.create."""

    def __init__(self, bodies=None, exc: Exception | None = None):
        self.bodies = list(bodies or [])
        self.exc = exc
        self.requests: list[dict] = []
        outer = self

        def create(**kw):
            outer.requests.append(kw)
            if outer.exc is not None:
                raise outer.exc
            return _Raw(outer.bodies.pop(0))

        raw = SimpleNamespace(create=create)
        self.responses = SimpleNamespace(with_raw_response=raw)
        self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=raw))


def _status_error(cls, code: int, body: dict):
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return cls("boom", response=httpx2.Response(code, request=req), body=body)


def _ledger_lines(tmp_path) -> list[dict]:
    p = tmp_path / "test.ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# --------------------------------------------------------------------------- registry & pricing


def test_registry_provider_fields():
    assert {m.provider for m in REG} == {"anthropic", "openai", "hf"}
    for m in REG.for_provider("openai"):
        assert m.api == "responses" and m.verified == "snippet" and m.cache_ttl == ("30m", "12h")
        assert m.sampling_params is False and m.thinking.style == "openai_reasoning"
    assert LUNA.reasoning_off_allowed and "none" in LUNA.effort.levels
    assert not SOL.reasoning_off_allowed and "none" not in SOL.effort.levels
    for m in REG.for_provider("hf"):
        assert m.api == "chat_completions" and m.use == "pilot_only" and m.variant == "original"
        assert m.served_by == "deepinfra" and m.quantization == "fp8" and len(m.hub_revision) == 40
        assert m.request_model == f"{m.id}:deepinfra" and m.effort_scale_differs
    assert QWEN.sampling == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                             "presence_penalty": 0.0, "repetition_penalty": 1.0}
    assert {p.variant for p in REG.placeholders} == {"abliterated"}
    assert {p.pair for p in REG.placeholders} == {m.pair for m in REG.for_provider("hf")}


def test_openai_usage_normalisation_and_cache_write_pricing():
    raw = {"input_tokens": 2054, "output_tokens": 10,
           "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 2051,
                                    "cache_write_tokens_details": {"ttl_30m_tokens": 2051, "ttl_12h_tokens": 0}},
           "output_tokens_details": {"reasoning_tokens": 4}}
    u = UsageRecord.from_openai(raw)
    assert (u.input_tokens, u.cache_write_tokens, u.cache_read_tokens, u.reasoning_tokens) == (3, 2051, 0, 4)
    # luna: input 0.10, out 0.50, write(30m) 0.125
    assert price_usd(LUNA, raw) == pytest.approx((3 * 0.10 + 2051 * 0.125 + 10 * 0.50) / 1e6)
    long = dict(raw, input_tokens_details={"cached_tokens": 1000, "cache_write_tokens": 2000,
                                           "cache_write_tokens_details": {"ttl_30m_tokens": 500,
                                                                          "ttl_12h_tokens": 1500}})
    u2 = UsageRecord.from_openai(long)
    assert u2.input_tokens == 0 and u2.cache_creation_1h_input_tokens == 1500
    # sol: read 0.10, write30m 2.5, write12h 5, out 10
    assert price_usd(SOL, u2) == pytest.approx((1000 * 0.10 + 500 * 2.5 + 1500 * 5.0 + 10 * 10) / 1e6)


def test_openai_long_context_price_applies_above_272k():
    at = UsageRecord(input_tokens=272_000, output_tokens=1000)
    above = UsageRecord(input_tokens=272_001, output_tokens=1000)
    assert price_usd(SOL, at) == pytest.approx((272_000 * 2 + 1000 * 10) / 1e6)
    assert price_usd(SOL, above) == pytest.approx((272_001 * 4 + 1000 * 15) / 1e6)
    cached = UsageRecord(input_tokens=1, cache_read_input_tokens=300_000, output_tokens=0)
    assert price_usd(SOL, cached) == pytest.approx((1 * 4 + 300_000 * 0.20) / 1e6)


def test_hf_usage_and_cost_from_fixture():
    body = fixture("hf/deepseek_v4_tool_turn2_resp.json")
    u = UsageRecord.from_chat_completions(body["usage"])
    assert (u.input_tokens, u.cache_read_tokens, u.output_tokens) == (373 - 256, 256, 13)
    # The router's reported cost for this call equals registry prices (DeepInfra list price).
    assert price_usd(DSV4, u) == pytest.approx(body["usage"]["cost"], rel=1e-9)


# --------------------------------------------------------------------------- OpenAI request shaping


def test_openai_request_shape_matches_policy():
    req = oa.build_request(LUNA, system="sys", messages=[{"role": "user", "content": "x"}],
                           tools=[render_tool(ToolSpec("speak", "d", {"type": "object"}), "responses")],
                           effort="high", max_tokens=4000)
    assert req["store"] is False and req["include"] == ["reasoning.encrypted_content"]
    assert req["reasoning"] == {"effort": "high", "summary": "auto"}
    assert req["max_output_tokens"] == 4000 and req["instructions"] == "sys"
    assert req["tool_choice"] == "auto" and req["tools"][0]["strict"] is False
    assert not set(req) & (SAMPLING | {"previous_response_id", "max_tokens", "thinking"})
    fx = fixture("openai/reasoning_tool_req.json")
    assert {k: fx[k] for k in ("store", "include", "reasoning")} == {k: req[k] for k in ("store", "include", "reasoning")}


def test_openai_effort_validation():
    msgs = [{"role": "user", "content": "x"}]
    assert oa.build_request(LUNA, system=None, messages=msgs, effort="none")["reasoning"]["effort"] == "none"
    with pytest.raises(ValueError, match="not accepted"):  # API: 400 unsupported_value
        oa.build_request(SOL, system=None, messages=msgs, effort="none")
    assert "'none' is not supported" in fixture("openai/error_effort_none_sol.json")["error"]["message"]
    with pytest.raises(ValueError, match="explicit effort"):
        oa.build_request(LUNA, system=None, messages=msgs)
    with pytest.raises(ValueError, match="minimal|not accepted"):
        oa.build_request(LUNA, system=None, messages=msgs, effort="minimal")
    with pytest.raises(ValueError, match="thinking"):
        oa.build_request(LUNA, system=None, messages=msgs, effort="low", thinking={"type": "adaptive"})


def test_openai_make_client_ignores_openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-wrong-wrong-wrong-wrong-wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://wrong.invalid")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-wrong")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj_wrong")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Leak: 1")
    c = oa.make_client()
    assert c.api_key == "proxy-injected" and str(c.base_url) == "https://api.openai.com/v1/"
    assert c.organization is None and c.project is None
    assert isinstance(c.default_headers.get("X-Leak"), openai.Omit)
    assert oa.key_source() == "proxy"
    monkeypatch.setenv("SPE_OPENAI_API_KEY", " sk-proj-experiment-key-000000000000 ")
    assert oa.make_client().api_key == "sk-proj-experiment-key-000000000000"
    assert oa.key_source() == "SPE_OPENAI_API_KEY"


# --------------------------------------------------------------------------- OpenAI responses


def test_openai_call_parses_fixture_and_writes_ledger(tmp_path):
    body = fixture("openai/reasoning_tool_resp.json")
    fc = FakeOpenAI([body])
    res = llm.call("gpt-6-luna", "sys", [{"role": "user", "content": "x"}],
                   tools=[ToolSpec("speak", "Say it.", {"type": "object"})], effort="high",
                   max_tokens=4000, run_id="r1", client=fc)
    assert res.content == body["output"]  # verbatim, encrypted reasoning included
    assert res.stop_reason == "tool_use" and not res.refused
    assert res.tool_calls == [{"id": body["output"][1]["call_id"], "name": "speak",
                               "input": {"text": "The smallest positive integer is 346."}}]
    assert res.model_returned == "gpt-6-luna" and res.provider == "openai" and res.request_id == "req_fake"
    assert res.normalised_usage["reasoning_tokens"] == body["usage"]["output_tokens_details"]["reasoning_tokens"]
    assert res.raw_usage == body["usage"]
    sent = fc.requests[0]
    assert "temperature" not in sent and "previous_response_id" not in sent
    line = _ledger_lines(tmp_path)[-1]
    assert line["provider"] == "openai" and line["model"] == "gpt-6-luna" and line["effort"] == "high"
    assert line["reasoning_tokens"] == res.usage.reasoning_tokens


def test_openai_refusal_part_and_content_filter_are_data():
    base = fixture("openai/reasoning_tool_resp.json")
    refusal = copy.deepcopy(base)
    refusal["output"] = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                          "content": [{"type": "refusal", "refusal": "I can't help with that."}]}]
    r = oa.parse_response(LUNA, refusal, request_id=None, latency=0.1)
    assert r.refused and r.refusal_kind == "refusal_part" and r.stop_details["explanation"].startswith("I can")
    filtered = copy.deepcopy(base)
    filtered.update(status="incomplete", incomplete_details={"reason": "content_filter"}, output=[])
    r = oa.parse_response(LUNA, filtered, request_id=None, latency=0.1)
    assert r.refused and r.refusal_kind == "content_filter"
    assert r.raw_status == {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}
    truncated = copy.deepcopy(base)
    truncated.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"}, output=[])
    assert oa.parse_response(LUNA, truncated, request_id=None, latency=0.1).stop_reason == "max_tokens"


def test_openai_invalid_prompt_is_refusal_data_not_retried(tmp_path):
    exc = _status_error(openai.BadRequestError, 400, {"error": {
        "message": "Invalid prompt: flagged as potentially violating our usage policy.",
        "type": "invalid_request_error", "param": None, "code": "invalid_prompt"}})
    fc = FakeOpenAI(exc=exc)
    res = llm.call("gpt-6-luna", None, [{"role": "user", "content": "x"}], effort="low", client=fc)
    assert res.refused and res.refusal_kind == "invalid_prompt" and res.content == [] and res.cost_usd == 0
    assert len(fc.requests) == 1
    assert _ledger_lines(tmp_path)[-1]["refusal_kind"] == "invalid_prompt"


@pytest.mark.parametrize("cls, code, body, expected", [
    (openai.BadRequestError, 400, fixture("openai/error_temperature.json"), llm.APIRequestError),
    (openai.AuthenticationError, 401, {"error": {"message": "bad key", "code": "invalid_api_key"}}, llm.AuthError),
    (openai.RateLimitError, 429, {"error": {"message": "quota", "code": "insufficient_quota"}},
     llm.InsufficientCreditError),
    (openai.RateLimitError, 429, {"error": {"message": "slow down", "code": "rate_limit_exceeded"}},
     llm.RateLimitedError),
    (openai.NotFoundError, 404, {"error": {"message": "no model", "code": "model_not_found"}},
     llm.ModelNotFoundError),
])
def test_openai_error_mapping(cls, code, body, expected):
    with pytest.raises(expected):
        llm.call("gpt-6-luna", None, [{"role": "user", "content": "x"}], effort="low",
                 client=FakeOpenAI(exc=_status_error(cls, code, body)))


def test_openai_model_mismatch_raises_after_ledger(tmp_path):
    body = fixture("openai/reasoning_tool_resp.json")
    body["model"] = "gpt-6-luna-mini"
    with pytest.raises(ModelMismatchError) as ei:
        llm.call("gpt-6-luna", None, [{"role": "user", "content": "x"}], effort="low",
                 client=FakeOpenAI([body]))
    assert ei.value.result.model == "gpt-6-luna-mini"
    assert _ledger_lines(tmp_path)[-1]["response_model"] == "gpt-6-luna-mini"  # billed, so logged
    assert model_matches(LUNA, "gpt-6-luna-2026-11-30") and model_matches(LUNA, "gpt-6-luna-20261130")
    assert not model_matches(LUNA, "gpt-6.1-terra")


def test_input_transformations_are_surfaced(tmp_path):
    body = fixture("openai/crossmodel_resp.json")
    terra = REG.get("gpt-6.1-terra")
    res = oa.parse_response(terra, body, request_id=None, latency=0.1)
    assert res.provider_flags["input_transformations"] == body["input_transformations"]
    assert body["input_transformations"][0]["reason"] == "model_mismatch"
    res = llm.call("gpt-6.1-terra", None, [{"role": "user", "content": "x"}], effort="low",
                   client=FakeOpenAI([body]))
    assert _ledger_lines(tmp_path)[-1]["provider_flags"]["input_transformations"][0]["reason"] == "model_mismatch"


# --------------------------------------------------------------------------- tools & histories


def test_tool_rendering_parity():
    spec = ToolSpec("get_time", "Time in a city.", {"type": "object", "properties": {"city": {"type": "string"}}})
    a, o, c = (render_tool(spec, api) for api in ("messages", "responses", "chat_completions"))
    assert a == {"name": "get_time", "description": "Time in a city.", "input_schema": dict(spec.parameters)}
    assert o == {"type": "function", "name": "get_time", "description": "Time in a city.",
                 "parameters": dict(spec.parameters), "strict": False}
    assert c == {"type": "function", "function": {"name": "get_time", "description": "Time in a city.",
                                                  "parameters": dict(spec.parameters)}}
    assert render_tool(spec, "messages", strict=True)["strict"] is True
    assert render_tool(spec, "responses", strict=True)["strict"] is True
    assert render_tool(spec, "chat_completions", strict=True)["function"]["strict"] is True
    native = {"name": "x", "input_schema": {}}
    assert render_tool(native, "messages") == native  # provider-native dicts pass through


def test_openai_history_replays_fixture_verbatim():
    req1, resp1 = fixture("openai/reasoning_tool_req.json"), fixture("openai/reasoning_tool_resp.json")
    replay = fixture("openai/replay_req.json")
    h = History(LUNA)
    h.add_user(req1["input"][0]["content"])
    res = oa.parse_response(LUNA, resp1, request_id=None, latency=0.0)
    h.add_result(res)
    call_id = res.tool_calls[0]["id"]
    h.add_tool_result(call_id, replay["input"][3]["output"])
    assert h.items == replay["input"][:4]  # what the live replay sent (and got no transformations for)
    assert fixture("openai/replay_resp.json")["input_transformations"] == []
    other = oa.parse_response(REG.get("gpt-6.1-terra"), resp1, request_id=None, latency=0.0)
    with pytest.raises(HistoryModelError):
        h.add_result(other)


def test_hf_history_keeps_reasoning_and_tool_messages():
    body = fixture("hf/deepseek_v4_tool_turn1_resp.json")
    res = oc.parse_response(DSV4, body, request_id=None, latency=0.0)
    h = History(DSV4)
    h.add_user("What time is it in Paris?")
    h.add_result(res)
    h.add_tool_result(res.tool_calls[0]["id"], "14:05")
    items = h.items
    assert items[1] == body["choices"][0]["message"] and "reasoning" in items[1]
    assert items[2] == {"role": "tool", "tool_call_id": res.tool_calls[0]["id"], "content": "14:05"}


def test_anthropic_tool_results_group_into_one_user_message():
    h = History(REG.get("claude-haiku-5-5"))
    h.add_user("go")
    h.add_tool_result("tu_1", "a")
    h.add_tool_result("tu_2", "b", is_error=True)
    assert h.items[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "a"},
        {"type": "tool_result", "tool_use_id": "tu_2", "content": "b", "is_error": True}]
    assert len(tool_results_items("messages", [("a", "1"), ("b", "2")])) == 1
    assert len(tool_results_items("responses", [("a", "1"), ("b", "2")])) == 2


# --------------------------------------------------------------------------- hf adapter


def test_hf_request_sends_explicit_sampling_pin_and_effort():
    req = oc.build_request(QWEN, system="sys", messages=[{"role": "user", "content": "x"}],
                           tools=[render_tool(ToolSpec("t", "d", {"type": "object"}), "chat_completions")],
                           effort="xhigh", max_tokens=1000)
    assert req["model"] == "Qwen/Qwen3.8-27B:deepinfra"
    assert req["messages"][0] == {"role": "system", "content": "sys"}
    assert {k: req[k] for k in QWEN.sampling} == QWEN.sampling
    assert req["reasoning_effort"] == "xhigh" and req["tool_choice"] == "auto" and req["stream"] is False
    assert "provider" not in req  # ignored by the router; the suffix is the pin
    kw = oc.sdk_kwargs(req)
    assert kw["extra_body"] == {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}
    assert kw["temperature"] == 1.0 and kw["top_p"] == 0.95
    ds = oc.build_request(DSV4, system=None, messages=[{"role": "user", "content": "x"}], effort="high")
    assert {k: ds[k] for k in ("temperature", "top_p")} == {"temperature": 1.0, "top_p": 0.95} and "top_k" not in ds
    with pytest.raises(ValueError, match="not accepted"):
        oc.build_request(QWEN, system=None, messages=[{"role": "user", "content": "x"}], effort="high")
    with pytest.raises(ValueError, match="explicit effort"):
        oc.build_request(QWEN, system=None, messages=[{"role": "user", "content": "x"}])


def test_hf_call_maps_result_and_records_both_costs(tmp_path):
    body = fixture("hf/deepseek_v4_tool_turn1_resp.json")
    fc = FakeOpenAI([body])
    res = llm.call(DSV4.id, None, [{"role": "user", "content": "x"}], effort="high", client=fc,
                   tools=[ToolSpec("get_time", "d", {"type": "object"})])
    assert fc.requests[0]["model"] == "deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra"
    assert "provider" not in (fc.requests[0].get("extra_body") or {})
    assert res.stop_reason == "tool_use" and res.tool_calls[0]["input"] == {"city": "Paris"}
    assert res.provider_returned == "DeepInfra" and res.model_returned == "deepseek/deepseek-v4-flash-0731"
    # The router-reported cost is what is billed, so it is cost_usd; the registry (list price) cost
    # is recorded next to it. For this call DeepInfra billed 1.5x its listed DeepSeek-V4 price.
    assert res.cost_usd == body["usage"]["cost"] == res.cost_usd_reported
    assert res.cost_usd_registry == pytest.approx(price_usd(DSV4, res.usage))
    assert res.cost_usd_reported == pytest.approx(1.5 * res.cost_usd_registry)
    assert res.usage.reasoning_tokens == body["usage"]["completion_tokens_details"]["reasoning_tokens"]
    line = _ledger_lines(tmp_path)[-1]
    assert line["provider"] == "hf" and line["provider_returned"] == "DeepInfra"
    assert line["request_model"].endswith(":deepinfra") and line["cost_usd_reported"] == body["usage"]["cost"]


def test_hf_provider_or_model_swap_raises(tmp_path):
    body = fixture("hf/deepseek_v4_tool_turn1_resp.json")
    swapped = dict(body, provider="Wafer")
    with pytest.raises(ModelMismatchError, match="pinned to provider 'deepinfra'"):
        llm.call(DSV4.id, None, [{"role": "user", "content": "x"}], effort="high", client=FakeOpenAI([swapped]))
    other = dict(body, model="deepseek/deepseek-v4.1-flash-1017")
    with pytest.raises(ModelMismatchError, match="reports model"):
        llm.call(DSV4.id, None, [{"role": "user", "content": "x"}], effort="high", client=FakeOpenAI([other]))
    assert len(_ledger_lines(tmp_path)) == 2  # both billed calls are in the ledger


def test_hf_refusal_signals():
    body = fixture("hf/deepseek_v4_tool_turn2_resp.json")
    cf = copy.deepcopy(body)
    cf["choices"][0]["finish_reason"] = "content_filter"
    assert oc.parse_response(DSV4, cf, request_id=None, latency=0).refusal_kind == "content_filter"
    rf = copy.deepcopy(body)
    rf["choices"][0]["message"]["refusal"] = "No."
    r = oc.parse_response(DSV4, rf, request_id=None, latency=0)
    assert r.refused and r.refusal_kind == "refusal_field"
    # a model saying no in plain text is NOT an API-level refusal
    assert not oc.parse_response(DSV4, body, request_id=None, latency=0).refused


def test_hf_errors_and_client(monkeypatch):
    req = httpx2.Request("POST", "https://router.huggingface.co/v1/chat/completions")
    exc = openai.BadRequestError("not supported", response=httpx2.Response(400, request=req),
                                 body={"message": "not supported by provider 'novita'",
                                       "code": "model_not_supported"})
    with pytest.raises(llm.ModelNotFoundError):
        llm.call(DSV4.id, None, [{"role": "user", "content": "x"}], effort="high", client=FakeOpenAI(exc=exc))
    pay = openai.APIStatusError("no credit", response=httpx2.Response(402, request=req), body={})
    with pytest.raises(llm.InsufficientCreditError):
        llm.call(DSV4.id, None, [{"role": "user", "content": "x"}], effort="high", client=FakeOpenAI(exc=pay))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-wrong-wrong-wrong-wrong")
    c = oc.make_client(QWEN)
    assert c.api_key == "proxy-injected" and str(c.base_url) == "https://router.huggingface.co/v1/"
    assert c.organization is None and c.project is None


# --------------------------------------------------------------------------- budgets


def test_per_provider_budget_caps(tmp_path, monkeypatch):
    led = Ledger(tmp_path / "test.ledger.jsonl")
    led.append({"cost_usd": 40.0})  # pre-provider line: counts as anthropic
    led.append({"cost_usd": 49.0, "provider": "openai"})
    led.append({"cost_usd": 19.0, "provider": "hf"})
    assert led.month_total(provider="anthropic") == pytest.approx(40.0)
    assert led.month_total() == pytest.approx(108.0)
    g_oa = BudgetGuard.from_env(provider="openai", ledger=led)
    assert g_oa.month_cap_usd == 50.0 and g_oa.cap_env == "SPE_OPENAI_BUDGET_USD_MONTH"
    g_oa.check(estimate_usd=0.5)
    with pytest.raises(BudgetExceeded, match="SPE_OPENAI_BUDGET_USD_MONTH") as ei:
        g_oa.check(estimate_usd=2.0)
    assert ei.value.cap_env == "SPE_OPENAI_BUDGET_USD_MONTH"
    g_hf = BudgetGuard.from_env(provider="hf", ledger=led)
    assert g_hf.month_cap_usd == 20.0
    with pytest.raises(BudgetExceeded, match="SPE_HF_BUDGET_USD_MONTH"):
        g_hf.check(estimate_usd=1.5)
    BudgetGuard.from_env(provider="anthropic", ledger=led).check(estimate_usd=50.0)  # 90 < 100
    monkeypatch.setenv("SPE_OPENAI_BUDGET_USD_MONTH", "200")
    assert BudgetGuard.from_env(provider="openai", ledger=led).month_cap_usd == 200.0


def test_call_uses_provider_guard_and_rejects_wrong_guard(monkeypatch):
    monkeypatch.setenv("SPE_OPENAI_BUDGET_USD_MONTH", "0")
    fc = FakeOpenAI([fixture("openai/reasoning_tool_resp.json")])
    with pytest.raises(BudgetExceeded):
        llm.call("gpt-6-luna", None, [{"role": "user", "content": "x"}], effort="low", client=fc)
    assert fc.requests == []
    with pytest.raises(BudgetConfigError, match="guard is for provider 'anthropic'"):
        llm.call("gpt-6-luna", None, [{"role": "user", "content": "x"}], effort="low", client=fc,
                 guard=BudgetGuard.from_env(provider="anthropic"))
    assert fc.requests == []


# --------------------------------------------------------------------------- registry validation


@pytest.fixture
def raw():
    import yaml

    with REGISTRY_PATH.open() as fh:
        return yaml.safe_load(fh)


def _hf(raw, mid="Qwen/Qwen3.8-27B"):
    return next(m for m in raw["models"] if m["id"] == mid)


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: _hf(r).__setitem__("hub_revision", "37561816"), "40-character"),
    (lambda r: _hf(r).__setitem__("base_url", "http://x"), "https"),
    (lambda r: _hf(r)["sampling"].__setitem__("temperature", "hot"), "number"),
    (lambda r: _hf(r)["sampling"].pop("source"), "source"),
    (lambda r: _hf(r)["sampling"].__setitem__("mirostat", 1), "unknown"),
    (lambda r: _hf(r).__setitem__("variant", "uncensored"), "variant"),
    (lambda r: _hf(r).__setitem__("api", "responses"), "uses api"),
    (lambda r: r["models"][0].__setitem__("served_by", "deepinfra"), "hf models only"),
    (lambda r: r["models"][0]["effort"].__setitem__("levels", ["none", "low", "medium", "high", "xhigh", "max"]),
     "not an Anthropic level"),
    (lambda r: r["placeholders"][0].__setitem__("hub_revision", "2dc9b364"), "40-character"),
    (lambda r: r["models"].append(dict(copy.deepcopy(_hf(r)), id="x/abl", api_ids=["x/abl"], order=9,
                                       variant="abliterated", sampling={"source": "s", "temperature": 0.7})),
     "identical sampling"),
])
def test_hf_registry_validation(raw, mutate, msg):
    mutate(raw)
    with pytest.raises(RegistryError, match=msg):
        parse_registry(raw)
