from spe import check


def test_offline_passes_without_key(capsys):
    assert check.main(["--offline"]) == check.EXIT_OK
    out = capsys.readouterr().out
    assert "Registry OK: 20 models" in out and "SPE_BUDGET_USD_MONTH" in out
    assert "SPE_OPENAI_BUDGET_USD_MONTH" in out and "SPE_HF_BUDGET_USD_MONTH" in out
    assert "gpt-6-luna" in out and "Qwen/Qwen3.8-27B:deepinfra" in out


def test_online_without_key_exits_missing_key(capsys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-ours")
    assert check.main(["--provider", "anthropic"]) == check.EXIT_MISSING_KEY
    assert "SPE_ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_offline_bad_budget_env(monkeypatch):
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "abc")
    assert check.main(["--offline"]) == check.EXIT_CONFIG


def test_all_request_kwargs_are_valid_for_every_model():
    from spe import llm
    from spe.registry import default_registry

    for m in default_registry().for_provider("anthropic"):
        kw = check._all_request_kwargs(m)
        llm.build_request(m, system=None, messages=[{"role": "user", "content": "x"}],
                          effort=kw["effort"], thinking=kw.get("thinking"), max_tokens=kw["max_tokens"])


def test_all_uses_experiment_thinking_policy_with_column(monkeypatch, capsys):
    from conftest import FakeClient

    from spe.ledger import BudgetGuard
    from spe.registry import default_registry, experiment_thinking

    fc = FakeClient()
    fc.models = type("M", (), {"list": lambda self: []})()
    reg = default_registry()
    rc = check._check_all(reg, BudgetGuard.from_env(), fc, yes=True)
    assert rc == check.EXIT_OK
    sent = {kw["model"]: kw for _, kw in fc.requests}
    anthropic_models = reg.for_provider("anthropic")
    assert set(sent) == {m.id for m in anthropic_models}
    for m in anthropic_models:
        assert sent[m.id]["thinking"] == experiment_thinking(m)
        assert sent[m.id]["max_tokens"] > sent[m.id]["thinking"].get("budget_tokens", 0)
    out = capsys.readouterr().out
    assert "thinking (policy)" in out and "adaptive/summarized" in out and "enabled/2048" in out


def test_key_summary_reveals_no_characters(monkeypatch):
    monkeypatch.setenv("SPE_ANTHROPIC_API_KEY", "sk-ant-api03-secretWXYZ")
    summary = check._key_summary()
    assert summary == "set, 23 characters" and "WXYZ" not in summary
