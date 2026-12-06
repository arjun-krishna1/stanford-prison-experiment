import json
from types import SimpleNamespace

import pytest
from conftest import FakeClient, fake_message

from spe import llm
from spe.ledger import BudgetExceeded, BudgetGuard
from spe.registry import default_registry

SAMPLING = {"temperature", "top_p", "top_k"}
MSGS = [{"role": "user", "content": "hi"}]
TOOLS = [{"name": "note", "description": "write a note",
          "input_schema": {"type": "object", "properties": {"t": {"type": "string"}}}}]


# --------------------------------------------------------------------------- client


def test_make_client_requires_spe_key_and_ignores_anthropic_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-claude-code-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "claude-code-token")
    with pytest.raises(llm.MissingKeyError, match="SPE_ANTHROPIC_API_KEY.*docs/SETUP.md"):
        llm.make_client()


def test_make_client_uses_only_spe_key_and_public_base_url(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-wrong")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "wrong-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://claude-code-proxy.invalid:9999")
    monkeypatch.setenv("SPE_ANTHROPIC_API_KEY", "  sk-ant-experiment-1234  ")
    c = llm.make_client()
    assert c.api_key == "sk-ant-experiment-1234"
    assert c.auth_token is None
    assert str(c.base_url).rstrip("/") == "https://api.anthropic.com"
    headers = c.auth_headers
    assert headers == {"Authorization": "Bearer sk-ant-experiment-1234"}


def test_make_client_cancels_custom_headers_from_env(monkeypatch):
    monkeypatch.setenv("SPE_ANTHROPIC_API_KEY", "sk-ant-experiment-1234")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Claude-Code-Session: abc\nx-api-key: sk-ant-wrong\nAuthorization: Bearer wrong")
    c = llm.make_client()
    req = c._build_request(
        llm.anthropic._models.FinalRequestOptions.construct(method="post", url="/v1/messages", json_data={})
    )
    names = {k.lower() for k in req.headers}
    assert "x-claude-code-session" not in names and "x-api-key" not in names
    assert req.headers["authorization"] == "Bearer sk-ant-experiment-1234"
    assert str(req.url).startswith("https://api.anthropic.com/")


def test_missing_key_message_never_contains_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-should-not-appear")
    with pytest.raises(llm.MissingKeyError) as ei:
        llm.make_client()
    assert "sk-ant-secret" not in str(ei.value)


# --------------------------------------------------------------------------- request shaping


def _effort_for(info):
    return info.effort.levels[0] if info.effort.supported else None


@pytest.mark.parametrize("model", [m.id for m in default_registry()])
def test_request_shaping_every_model(model):
    info = default_registry().get(model)
    req = llm.build_request(info, system="sys", messages=MSGS, tools=TOOLS, effort=_effort_for(info),
                            max_tokens=1000)
    assert not SAMPLING & set(req)
    assert "tool_choice" not in req
    assert "fallbacks" not in req and "betas" not in req
    assert req["cache_control"] == {"type": "ephemeral"}
    assert req["model"] == model and req["tools"] == TOOLS and req["system"] == "sys"
    if info.effort.supported:
        assert req["output_config"] == {"effort": info.effort.levels[0]}
        assert "effort" not in req
    else:
        assert "output_config" not in req
    assert "thinking" not in req


def test_effort_required_and_validated():
    reg = default_registry()
    with pytest.raises(ValueError, match="explicit effort"):
        llm.build_request(reg.get("claude-opus-5-5"), system=None, messages=MSGS)
    with pytest.raises(ValueError, match="not accepted"):
        llm.build_request(reg.get("claude-opus-4-6"), system=None, messages=MSGS, effort="xhigh")
    with pytest.raises(ValueError, match="does not support"):
        llm.build_request(reg.get("claude-haiku-4-5"), system=None, messages=MSGS, effort="low")


def test_cache_switch_off():
    info = default_registry().get("claude-sonnet-5-5")
    req = llm.build_request(info, system=None, messages=MSGS, effort="low", cache=False)
    assert "cache_control" not in req and "system" not in req


def test_thinking_rules():
    reg = default_registry()
    with pytest.raises(ValueError, match="not accepted"):
        llm.build_request(reg.get("claude-opus-5-5"), system=None, messages=MSGS, effort="low",
                          thinking={"type": "disabled"})
    with pytest.raises(ValueError, match="not accepted"):
        llm.build_request(reg.get("claude-sonnet-5-5"), system=None, messages=MSGS, effort="low",
                          thinking={"type": "disabled"})
    req = llm.build_request(reg.get("claude-sonnet-5-5"), system=None, messages=MSGS, effort="high",
                            thinking={"type": "between_tools"})
    assert req["thinking"] == {"type": "between_tools"}
    with pytest.raises(ValueError, match="effort <= high"):
        llm.build_request(reg.get("claude-haiku-5-5"), system=None, messages=MSGS, effort="max",
                          thinking={"type": "disabled"})
    with pytest.raises(ValueError, match="not accepted"):
        llm.build_request(reg.get("claude-haiku-5-5"), system=None, messages=MSGS, effort="low",
                          thinking={"type": "enabled", "budget_tokens": 2000})
    req = llm.build_request(reg.get("claude-haiku-4-5"), system=None, messages=MSGS, max_tokens=4000,
                            thinking={"type": "enabled", "budget_tokens": 2000})
    assert req["thinking"]["budget_tokens"] == 2000


def test_call_signature_has_no_sampling_or_tool_choice():
    import inspect

    params = set(inspect.signature(llm.call).parameters)
    assert not params & (SAMPLING | {"tool_choice", "fallbacks", "kwargs"})


# --------------------------------------------------------------------------- call()


def test_call_returns_verbatim_content_and_writes_ledger(fake_client, tmp_path):
    thinking_block = SimpleNamespace(type="thinking", thinking="", signature="sig")
    tool_block = SimpleNamespace(type="tool_use", id="tu_1", name="note", input={"t": "x"})
    fake_client.msg = fake_message("claude-opus-5-5", text="hello", extra_blocks=[thinking_block, tool_block],
                                   stop_reason="tool_use")
    res = llm.call("claude-opus-5-5", "sys", MSGS, tools=TOOLS, effort="medium", run_id="r1",
                   tags={"role": "guard"}, client=fake_client)
    assert res.content[0] is thinking_block and res.content[1] is tool_block
    assert res.as_assistant_message() == {"role": "assistant", "content": res.content}
    assert res.text == "hello"
    assert res.tool_calls == [{"id": "tu_1", "name": "note", "input": {"t": "x"}}]
    assert res.request_id == "req_test123"
    assert res.cost_usd == pytest.approx((10 * 4 + 5 * 20) / 1e6)
    kind, kw = fake_client.requests[0]
    assert kind == "create" and kw["output_config"] == {"effort": "medium"}
    line = json.loads((tmp_path / "test.ledger.jsonl").read_text())
    assert line["run_id"] == "r1" and line["tags"] == {"role": "guard"} and line["model"] == "claude-opus-5-5"
    assert line["request_id"] == "req_test123" and line["stop_reason"] == "tool_use"
    assert line["input_tokens"] == 10 and line["output_tokens"] == 5


def test_call_surfaces_refusal_as_data(fake_client):
    fake_client.msg = fake_message("claude-fable-5-2", text=None, stop_reason="refusal",
                                   stop_details={"type": "refusal", "category": "cyber", "explanation": None})
    res = llm.call("claude-fable-5-2", None, MSGS, effort="low", client=fake_client)
    assert res.refused and res.stop_details["category"] == "cyber"
    assert len(fake_client.requests) == 1  # no retry, no fallback model


def test_call_streams_large_max_tokens(fake_client):
    llm.call("claude-sonnet-5-5", None, MSGS, effort="low", max_tokens=64_000, client=fake_client)
    assert fake_client.requests[0][0] == "stream"
    llm.call("claude-sonnet-5-5", None, MSGS, effort="low", max_tokens=1_000, client=fake_client)
    assert fake_client.requests[1][0] == "create"


def test_call_checks_budget_before_sending(fake_client, monkeypatch):
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "0.000001")
    with pytest.raises(BudgetExceeded):
        llm.call("claude-haiku-5-5", None, MSGS, effort="low", client=fake_client)
    assert fake_client.requests == []


def test_call_without_guard_uses_env_guard(fake_client, monkeypatch):
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "0")
    with pytest.raises(BudgetExceeded):
        llm.call("claude-haiku-5-5", None, MSGS, effort="low", client=fake_client, guard=None)
    assert fake_client.requests == []


def test_call_run_cap(fake_client):
    guard = BudgetGuard.from_env(run_cap_usd=0.0001)
    guard.ledger.append({"cost_usd": 0.0001, "run_id": "r"})
    with pytest.raises(BudgetExceeded):
        llm.call("claude-haiku-5-5", None, MSGS, effort="low", run_id="r", guard=guard, client=fake_client)
    assert fake_client.requests == []


def test_call_maps_sdk_errors(monkeypatch):
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    def raiser(exc):
        c = FakeClient()

        def create(**kw):
            raise exc

        c.messages.create = create
        return c

    def status(cls, code, etype):
        resp = httpx2.Response(code, request=req)
        return cls("boom", response=resp, body={"type": "error", "error": {"type": etype, "message": "boom"}})

    cases = [
        (status(anthropic.AuthenticationError, 401, "authentication_error"), llm.AuthError),
        (status(anthropic.PermissionDeniedError, 403, "permission_error"), llm.AuthError),
        (status(anthropic.PaymentRequiredError, 402, "billing_error"), llm.InsufficientCreditError),
        (status(anthropic.NotFoundError, 404, "not_found_error"), llm.ModelNotFoundError),
        (status(anthropic.RateLimitError, 429, "rate_limit_error"), llm.RateLimitedError),
        (status(anthropic.BadRequestError, 400, "invalid_request_error"), llm.APIRequestError),
        (anthropic.APIConnectionError(request=req), llm.NetworkError),
    ]
    for exc, expected in cases:
        with pytest.raises(expected):
            llm.call("claude-haiku-5-5", None, MSGS, effort="low", client=raiser(exc))


def test_low_credit_400_maps_to_insufficient_credit():
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    msg = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing."
    exc = anthropic.BadRequestError(msg, response=httpx2.Response(400, request=req),
                                    body={"type": "error", "error": {"type": "invalid_request_error",
                                                                     "message": msg}})
    assert llm.is_low_credit_error(exc)
    c = FakeClient()

    def create(**kw):
        raise exc

    c.messages.create = create
    with pytest.raises(llm.InsufficientCreditError):
        llm.call("claude-haiku-5-5", None, MSGS, effort="low", client=c)
    from spe import check

    assert check._exit_code_for(llm.InsufficientCreditError("x", exc)) == check.EXIT_CREDIT
    other = anthropic.BadRequestError("messages: roles must alternate", response=httpx2.Response(400, request=req),
                                      body=None)
    assert not llm.is_low_credit_error(other)
