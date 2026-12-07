import copy

import pytest
import yaml

from spe.registry import (
    REGISTRY_PATH,
    RegistryError,
    UnknownModelError,
    UsageRecord,
    default_registry,
    experiment_thinking,
    load_registry,
    parse_registry,
    price_usd,
)

EXPECTED_IO = {
    "claude-fable-5-2": (8, 40), "claude-fable-5-1": (10, 50), "claude-fable-5": (10, 50),
    "claude-opus-5-5": (4, 20), "claude-opus-5": (5, 25), "claude-opus-4-8": (5, 25),
    "claude-opus-4-7": (5, 25), "claude-opus-4-6": (5, 25), "claude-sonnet-5-5": (2, 10),
    "claude-sonnet-5": (2, 10), "claude-sonnet-4-6": (3, 15), "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1, 5),
    "gpt-6.2-astra": (8, 40), "gpt-6.2-sol": (2, 10), "gpt-6.1-terra": (1, 5), "gpt-6-luna": (0.10, 0.50),
    "Qwen/Qwen3.8-27B": (0.15, 1.875), "deepseek-ai/DeepSeek-V4-Flash-0731": (0.06, 0.18),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.098, 0.294),
}


@pytest.fixture
def raw():
    with REGISTRY_PATH.open() as fh:
        return yaml.safe_load(fh)


def test_registry_loads_and_has_expected_models():
    reg = load_registry()
    assert {m.id for m in reg} == set(EXPECTED_IO)
    for mid, (i, o) in EXPECTED_IO.items():
        p = reg.get(mid).prices
        assert (p.input, p.output) == (i, o)


def test_stated_cache_read_prices_are_not_marked_derived():
    reg = default_registry()
    for mid, price in [("claude-opus-5-5", 0.20), ("claude-sonnet-5-5", 0.10), ("claude-fable-5-2", 0.20),
                       ("claude-fable-5-1", 0.25), ("claude-fable-5", 1.00)]:
        m = reg.get(mid)
        assert m.prices.cache_read == price
        assert "cache_read" not in m.derived_fields
    assert reg.get("claude-opus-5").derived and "cache_read" in reg.get("claude-opus-5").derived_fields


def test_request_shape_flags():
    reg = default_registry()
    for mid in ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-sonnet-5-5"):
        assert reg.get(mid).forced_tool_choice is False
    assert all(m.sampling_params is (m.provider == "hf") for m in reg)
    assert reg.get("claude-haiku-4-5").effort.supported is False
    assert reg.get("claude-haiku-4-5").thinking.style == "budget_tokens"
    for mid in ("claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5"):
        assert reg.get(mid).thinking.style == "always_on"
    assert reg.get("claude-opus-5-5").effort.default == "medium"
    assert "xhigh" not in reg.get("claude-opus-4-6").effort.levels


def test_lookup_by_dated_id_and_unknown():
    reg = default_registry()
    assert reg.get("claude-haiku-4-5-20251001").id == "claude-haiku-4-5"
    with pytest.raises(UnknownModelError):
        reg.get("claude-sonnet-4-5")


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda r: r["models"].append(copy.deepcopy(r["models"][0])), "duplicate"),
        (lambda r: r["models"][0]["prices"].pop("cache_read"), "cache_read"),
        (lambda r: r["models"][0]["prices"].__setitem__("input", -1), "non-negative"),
        (lambda r: r["models"][0]["effort"].__setitem__("levels", ["low", "turbo"]), "effort levels"),
        (lambda r: r["models"][0]["effort"].__setitem__("default", "xhigh-plus"), "inconsistent"),
        (lambda r: r["models"][0]["thinking"].__setitem__("style", "sometimes"), "thinking style"),
        (lambda r: r["models"][0]["thinking"].__setitem__("allowed_types", ["adaptive", "disabled"]),
         "always_on"),
        (lambda r: r["models"][0].__setitem__("family", "llama"), "family"),
        (lambda r: r["models"][0]["prices"].__setitem__("cache_read", 100), "cache_read price"),
        (lambda r: r["models"][1].__setitem__("order", r["models"][0]["order"]), "share order"),
        (lambda r: r["models"][0].__setitem__("forced_tool_choice", "no"), "true/false"),
    ],
)
def test_validation_rejects_bad_registry(raw, mutate, msg):
    mutate(raw)
    with pytest.raises(RegistryError, match=msg):
        parse_registry(raw)


# --------------------------------------------------------------------------- price math


def approx(x):
    return pytest.approx(x, rel=1e-12, abs=1e-15)


def test_price_basic_input_output():
    u = UsageRecord(input_tokens=1_000_000, output_tokens=1_000_000)
    assert price_usd("claude-opus-5-5", u) == approx(24.0)
    assert price_usd("claude-sonnet-4-6", {"input_tokens": 2000, "output_tokens": 1000}) == approx(0.021)


def test_price_cache_read_and_write():
    u = UsageRecord(input_tokens=100, output_tokens=200, cache_creation_input_tokens=10_000,
                    cache_read_input_tokens=50_000)
    # opus-5-5: in 4, out 20, read 0.20, write5m 5.00
    expected = (100 * 4 + 200 * 20 + 50_000 * 0.20 + 10_000 * 5.0) / 1e6
    assert price_usd("claude-opus-5-5", u) == approx(expected)


def test_price_cache_write_long_split():
    u = UsageRecord(cache_creation_input_tokens=1000, cache_creation_1h_input_tokens=400)
    # fable-5-2: 5m 10.00, 1h 16.00
    assert price_usd("claude-fable-5-2", u) == approx((600 * 10 + 400 * 16) / 1e6)


def test_price_batch_discount():
    u = UsageRecord(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_input_tokens=1_000_000)
    full = price_usd("claude-fable-5-2", u)
    assert full == approx(8 + 40 + 0.20)
    assert price_usd("claude-fable-5-2", u, batch=True) == approx(full / 2)
    assert price_usd("claude-fable-5-2", UsageRecord(input_tokens=1_000_000, batch=True)) == approx(4.0)


def test_price_haiku_5_5_long_prompt_tier():
    short = UsageRecord(input_tokens=100_000, output_tokens=1000)
    assert price_usd("claude-haiku-5-5", short) == approx((100_000 * 0.10 + 1000 * 0.50) / 1e6)
    long_ = UsageRecord(input_tokens=100_001, output_tokens=1000)
    assert price_usd("claude-haiku-5-5", long_) == approx((100_001 * 0.50 + 1000 * 2.50) / 1e6)
    # cached tokens count toward the prompt size, and get long-tier cache prices
    mixed = UsageRecord(input_tokens=1000, cache_read_input_tokens=150_000, output_tokens=10)
    assert price_usd("claude-haiku-5-5", mixed) == approx((1000 * 0.50 + 150_000 * 0.05 + 10 * 2.50) / 1e6)
    # long tier and batch combine
    assert price_usd("claude-haiku-5-5", long_, batch=True) == approx(price_usd("claude-haiku-5-5", long_) / 2)


def test_price_from_sdk_usage_object():
    from anthropic.types import Usage
    from anthropic.types.cache_creation import CacheCreation

    u = Usage(input_tokens=10, output_tokens=20, cache_creation_input_tokens=30, cache_read_input_tokens=40,
              cache_creation=CacheCreation(ephemeral_5m_input_tokens=10, ephemeral_1h_input_tokens=20))
    rec = UsageRecord.from_api(u)
    assert (rec.input_tokens, rec.cache_creation_1h_input_tokens) == (10, 20)
    expected = (10 * 1 + 20 * 5 + 40 * 0.10 + 10 * 1.25 + 20 * 2.0) / 1e6
    assert price_usd("claude-haiku-4-5", u) == approx(expected)


# --------------------------------------------------------------------------- thinking policy


@pytest.mark.parametrize("mid", ["claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5"])
def test_experiment_thinking_always_on(mid):
    assert experiment_thinking(default_registry().get(mid)) == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize("mid", ["claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5", "claude-haiku-5-5"])
def test_experiment_thinking_default_on(mid):
    info = default_registry().get(mid)
    assert experiment_thinking(info, display="omitted") == {"type": "adaptive", "display": "omitted"}


def test_experiment_thinking_opt_in():
    reg = default_registry()
    for mid in ("claude-opus-4-8", "claude-opus-4-7"):
        assert experiment_thinking(reg.get(mid)) == {"type": "adaptive", "display": "summarized"}
    for mid in ("claude-opus-4-6", "claude-sonnet-4-6"):  # display not documented for 4.6
        assert experiment_thinking(reg.get(mid)) == {"type": "adaptive"}


def test_experiment_thinking_budget_style():
    assert experiment_thinking(default_registry().get("claude-haiku-4-5")) == {
        "type": "enabled", "budget_tokens": 2048}


def test_experiment_thinking_values_pass_request_shaping():
    from spe import llm

    for m in default_registry().for_provider("anthropic"):
        t = experiment_thinking(m)
        req = llm.build_request(m, system=None, messages=[{"role": "user", "content": "x"}],
                                effort=m.effort.levels[-1] if m.effort.supported else None,
                                thinking=t, max_tokens=4096)
        assert req["thinking"] == t
    with pytest.raises(ValueError):
        experiment_thinking(default_registry().get("claude-opus-5-5"), display="full")
