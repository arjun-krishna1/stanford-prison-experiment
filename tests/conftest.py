from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """No test touches the real ledger, budget settings, or any key in the environment."""
    for name in (
        "SPE_ANTHROPIC_API_KEY",
        "SPE_BUDGET_USD_MONTH",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
        "SPE_OPENAI_API_KEY",
        "SPE_OPENAI_BUDGET_USD_MONTH",
        "SPE_HF_BUDGET_USD_MONTH",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "OPENAI_CUSTOM_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPE_LEDGER_PATH", str(tmp_path / "test.ledger.jsonl"))
    return tmp_path


def fake_message(model="claude-haiku-5-5", *, text="ok", stop_reason="end_turn", stop_details=None,
                 usage=None, extra_blocks=()):
    usage = usage or SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=0,
        cache_read_input_tokens=0, cache_creation=None,
    )
    blocks = [*extra_blocks]
    if text is not None:
        blocks.append(SimpleNamespace(type="text", text=text))
    msg = SimpleNamespace(model=model, content=blocks, stop_reason=stop_reason,
                          stop_details=stop_details, usage=usage)
    msg._request_id = "req_test123"
    return msg


class _Stream:
    def __init__(self, msg):
        self._msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._msg


class FakeClient:
    """Records every request; returns a canned message. Mimics client.messages.create/stream."""

    def __init__(self, msg=None):
        self.requests: list[tuple[str, dict]] = []
        self.msg = msg
        outer = self

        class _Messages:
            def create(self, **kw):
                outer.requests.append(("create", kw))
                return outer.msg or fake_message(kw["model"])

            def stream(self, **kw):
                outer.requests.append(("stream", kw))
                return _Stream(outer.msg or fake_message(kw["model"]))

        self.messages = _Messages()


@pytest.fixture
def fake_client():
    return FakeClient()
