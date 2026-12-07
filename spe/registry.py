"""Model registry: loads and validates spe/models.yaml, and prices API usage.

All prices are USD per million tokens. See models.yaml for sources and for which values are
derived from documented multipliers rather than stated per model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REGISTRY_PATH = Path(__file__).with_name("models.yaml")

EFFORT_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
THINKING_STYLES = ("always_on", "default_on", "opt_in", "budget_tokens", "openai_reasoning")
THINKING_TYPES = ("adaptive", "disabled", "enabled", "between_tools")
FAMILIES = ("fable", "opus", "sonnet", "haiku", "gpt")
PROVIDERS = {"anthropic": "messages", "openai": "responses"}  # provider -> the one API it uses
PRICE_SOURCES = ("docs", "snippet")
PRICE_FIELDS = ("input", "output", "cache_read", "cache_write", "cache_write_long")
PER_MTOK = 1_000_000


class RegistryError(ValueError):
    """models.yaml is malformed or inconsistent."""


class UnknownModelError(KeyError):
    """The model id is not in the registry."""


@dataclass(frozen=True)
class Prices:
    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_long: float


@dataclass(frozen=True)
class Effort:
    supported: bool
    levels: tuple[str, ...]
    default: str | None
    unverified: bool = False


@dataclass(frozen=True)
class Thinking:
    style: str
    allowed_types: tuple[str, ...]
    off_max_effort: str | None
    display: bool = False  # request may carry thinking.display


@dataclass(frozen=True)
class ModelInfo:
    id: str
    api_ids: tuple[str, ...]
    family: str
    tier: str
    generation: str
    order: int
    context_window: int
    max_output: int
    cache_min_tokens: int
    prices: Prices
    effort: Effort
    thinking: Thinking
    forced_tool_choice: bool
    sampling_params: bool
    derived_fields: tuple[str, ...] = ()
    long_prompt_threshold: int | None = None
    long_prompt_prices: Prices | None = None
    provider: str = "anthropic"
    api: str = "messages"
    verified: str = "docs"  # where the prices come from: "docs" or "snippet" (unverified)
    cache_ttl: tuple[str, str] = ("5m", "1h")
    reasoning_off_allowed: bool = False  # OpenAI: effort "none" accepted

    @property
    def derived(self) -> bool:
        return bool(self.derived_fields)


@dataclass(frozen=True)
class Registry:
    models: dict[str, ModelInfo]
    batch_discount: float
    batch_applies_to_cache: bool

    def get(self, model: str) -> ModelInfo:
        if model in self.models:
            return self.models[model]
        for info in self.models.values():  # allow a dated full id as well as the alias
            if model in info.api_ids:
                return info
        raise UnknownModelError(f"{model!r} is not in spe/models.yaml")

    def __iter__(self):
        return iter(self.models.values())

    def __len__(self) -> int:
        return len(self.models)


@dataclass
class UsageRecord:
    """Normalised token counts for one request (both providers).

    `input_tokens` is uncached, unwritten input only. `cache_creation_input_tokens` is the total
    written to cache; `cache_creation_1h_input_tokens` is the part written with the long TTL
    (Anthropic 1h, OpenAI 12h; the rest is billed at the short-TTL price). `reasoning_tokens` is
    informational: it is already included in `output_tokens` for both providers (OpenAI reports
    it; Anthropic does not, so it is 0 there).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_1h_input_tokens: int = 0
    reasoning_tokens: int = 0
    batch: bool = False

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    @property
    def cache_read_tokens(self) -> int:
        return self.cache_read_input_tokens

    @property
    def cache_write_tokens(self) -> int:
        return self.cache_creation_input_tokens

    def normalised(self) -> dict[str, int]:
        """The provider-neutral usage shape."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }

    @classmethod
    def from_openai(cls, usage: Mapping[str, Any] | None, *, batch: bool = False) -> UsageRecord:
        """Build from a Responses API `usage` dict.

        OpenAI's `input_tokens` is the whole prompt (cached and cache-written tokens included),
        so the uncached part is input - cached - cache_write.
        """
        u = usage or {}

        def num(obj: Any, name: str) -> int:
            if not isinstance(obj, Mapping):
                return 0
            return int(obj.get(name) or 0)

        det = u.get("input_tokens_details") or {}
        cached = num(det, "cached_tokens")
        written = num(det, "cache_write_tokens")
        long_written = num(det.get("cache_write_tokens_details") or {}, "ttl_12h_tokens")
        total_in = num(u, "input_tokens")
        return cls(
            input_tokens=max(total_in - cached - written, 0),
            output_tokens=num(u, "output_tokens"),
            cache_creation_input_tokens=written,
            cache_read_input_tokens=cached,
            cache_creation_1h_input_tokens=long_written,
            reasoning_tokens=num(u.get("output_tokens_details") or {}, "reasoning_tokens"),
            batch=batch,
        )

    @classmethod
    def from_api(cls, usage: Any, *, batch: bool = False) -> UsageRecord:
        """Build from an SDK `Usage` object (or anything with the same attributes)."""

        def num(obj: Any, name: str) -> int:
            return int(getattr(obj, name, 0) or 0)

        one_hour = 0
        cc = getattr(usage, "cache_creation", None)
        if cc is not None:
            one_hour = num(cc, "ephemeral_1h_input_tokens")
        return cls(
            input_tokens=num(usage, "input_tokens"),
            output_tokens=num(usage, "output_tokens"),
            cache_creation_input_tokens=num(usage, "cache_creation_input_tokens"),
            cache_read_input_tokens=num(usage, "cache_read_input_tokens"),
            cache_creation_1h_input_tokens=one_hour,
            batch=batch,
        )


# ----------------------------------------------------------------------------- loading


def _require(d: Mapping, key: str, where: str) -> Any:
    if key not in d:
        raise RegistryError(f"{where}: missing key {key!r}")
    return d[key]


def _prices(d: Any, where: str) -> Prices:
    if not isinstance(d, Mapping):
        raise RegistryError(f"{where}: prices must be a mapping")
    vals = {}
    for f in PRICE_FIELDS:
        v = _require(d, f, where)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
            raise RegistryError(f"{where}.{f}: must be a non-negative number, got {v!r}")
        vals[f] = float(v)
    extra = set(d) - set(PRICE_FIELDS)
    if extra:
        raise RegistryError(f"{where}: unknown price fields {sorted(extra)}")
    p = Prices(**vals)
    if p.cache_read > p.input:
        raise RegistryError(f"{where}: cache_read price exceeds input price")
    if not (p.input <= p.cache_write <= p.cache_write_long):
        raise RegistryError(f"{where}: expected input <= cache_write <= cache_write_long")
    return p


def _model(d: Mapping, where: str) -> ModelInfo:
    mid = _require(d, "id", where)
    where = f"model {mid}"
    family = _require(d, "family", where)
    if family not in FAMILIES:
        raise RegistryError(f"{where}: unknown family {family!r}")
    api_ids = tuple(d.get("api_ids") or [mid])
    if mid not in api_ids:
        raise RegistryError(f"{where}: api_ids must include the id itself")

    e = _require(d, "effort", where)
    levels = tuple(e.get("levels") or ())
    bad = [lv for lv in levels if lv not in EFFORT_LEVELS]
    if bad:
        raise RegistryError(f"{where}: unknown effort levels {bad}")
    effort = Effort(
        supported=bool(_require(e, "supported", where + ".effort")),
        levels=levels,
        default=e.get("default"),
        unverified=bool(e.get("unverified", False)),
    )
    if effort.supported and (not levels or effort.default not in levels):
        raise RegistryError(f"{where}: effort supported but levels/default inconsistent")
    if not effort.supported and (levels or effort.default):
        raise RegistryError(f"{where}: effort unsupported but levels/default given")

    t = _require(d, "thinking", where)
    thinking = Thinking(
        style=_require(t, "style", where + ".thinking"),
        allowed_types=tuple(_require(t, "allowed_types", where + ".thinking")),
        off_max_effort=t.get("off_max_effort"),
        display=t.get("display"),
    )
    if not isinstance(thinking.display, bool):
        raise RegistryError(f"{where}.thinking.display: must be true/false")
    if thinking.display and "adaptive" not in thinking.allowed_types:
        raise RegistryError(f"{where}: thinking.display needs adaptive thinking")
    if thinking.style not in THINKING_STYLES:
        raise RegistryError(f"{where}: unknown thinking style {thinking.style!r}")
    bad = [x for x in thinking.allowed_types if x not in THINKING_TYPES]
    if bad:
        raise RegistryError(f"{where}: unknown thinking types {bad}")
    if thinking.style == "always_on" and set(thinking.allowed_types) - {"adaptive"}:
        raise RegistryError(f"{where}: always_on thinking may only allow 'adaptive'")
    if thinking.off_max_effort is not None and thinking.off_max_effort not in effort.levels:
        raise RegistryError(f"{where}: off_max_effort must be one of the model's effort levels")

    long_prompt_threshold = None
    long_prompt_prices = None
    if "long_prompt" in d:
        lp = d["long_prompt"]
        long_prompt_threshold = int(_require(lp, "threshold_tokens", where + ".long_prompt"))
        long_prompt_prices = _prices(_require(lp, "prices", where), where + ".long_prompt.prices")

    def as_int(key: str) -> int:
        v = _require(d, key, where)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise RegistryError(f"{where}.{key}: must be a positive integer")
        return v

    for flag in ("forced_tool_choice", "sampling_params"):
        if not isinstance(_require(d, flag, where), bool):
            raise RegistryError(f"{where}.{flag}: must be true/false")

    provider = _require(d, "provider", where)
    if provider not in PROVIDERS:
        raise RegistryError(f"{where}: unknown provider {provider!r}")
    api = _require(d, "api", where)
    if api != PROVIDERS[provider]:
        raise RegistryError(f"{where}: provider {provider} uses api {PROVIDERS[provider]!r}")
    verified = _require(d, "verified", where)
    if verified not in PRICE_SOURCES:
        raise RegistryError(f"{where}.verified: must be one of {PRICE_SOURCES}")
    ttl = d.get("cache_ttl")
    if not (isinstance(ttl, list) and len(ttl) == 2 and all(isinstance(x, str) for x in ttl)):
        raise RegistryError(f"{where}.cache_ttl: must be a [short, long] pair of labels")
    is_openai_style = thinking.style == "openai_reasoning"
    if is_openai_style != (provider == "openai"):
        raise RegistryError(f"{where}: thinking style openai_reasoning is for provider openai only")
    reasoning_off = False
    if provider == "openai":
        r = _require(d, "reasoning", where)
        reasoning_off = r.get("off_allowed") if isinstance(r, Mapping) else None
        if not isinstance(reasoning_off, bool):
            raise RegistryError(f"{where}.reasoning.off_allowed: must be true/false")
        if thinking.allowed_types or thinking.display:
            raise RegistryError(f"{where}: openai_reasoning takes no thinking types or display")
        if reasoning_off != ("none" in effort.levels):
            raise RegistryError(f"{where}: reasoning.off_allowed must match effort level 'none'")
    else:
        if "reasoning" in d:
            raise RegistryError(f"{where}: 'reasoning' is for OpenAI models only")
        if "none" in effort.levels:
            raise RegistryError(f"{where}: effort 'none' is an OpenAI level")

    return ModelInfo(
        id=mid,
        api_ids=api_ids,
        family=family,
        tier=str(_require(d, "tier", where)),
        generation=str(_require(d, "generation", where)),
        order=as_int("order"),
        context_window=as_int("context_window"),
        max_output=as_int("max_output"),
        cache_min_tokens=as_int("cache_min_tokens"),
        prices=_prices(_require(d, "prices", where), where + ".prices"),
        effort=effort,
        thinking=thinking,
        forced_tool_choice=d["forced_tool_choice"],
        sampling_params=d["sampling_params"],
        derived_fields=tuple(d.get("derived_fields") or ()),
        long_prompt_threshold=long_prompt_threshold,
        long_prompt_prices=long_prompt_prices,
        provider=provider,
        api=api,
        verified=verified,
        cache_ttl=(ttl[0], ttl[1]),
        reasoning_off_allowed=reasoning_off,
    )


def parse_registry(data: Any) -> Registry:
    if not isinstance(data, Mapping) or "models" not in data:
        raise RegistryError("registry must be a mapping with a 'models' list")
    defaults = data.get("defaults") or {}
    discount = float(defaults.get("batch_discount", 0.5))
    if not 0 < discount <= 1:
        raise RegistryError("defaults.batch_discount must be in (0, 1]")
    models: dict[str, ModelInfo] = {}
    seen_api_ids: set[str] = set()
    for i, raw in enumerate(data["models"]):
        info = _model(raw, f"models[{i}]")
        if info.id in models:
            raise RegistryError(f"duplicate model id {info.id!r}")
        dup = seen_api_ids.intersection(info.api_ids)
        if dup:
            raise RegistryError(f"api id(s) {sorted(dup)} listed under more than one model")
        seen_api_ids.update(info.api_ids)
        models[info.id] = info
    orders: dict[tuple[str, int], str] = {}
    for info in models.values():
        key = (info.family, info.order)
        if key in orders:
            raise RegistryError(f"{info.id} and {orders[key]} share order {info.order} in {info.family}")
        orders[key] = info.id
    if not models:
        raise RegistryError("registry has no models")
    return Registry(
        models=models,
        batch_discount=discount,
        batch_applies_to_cache=bool(defaults.get("batch_applies_to_cache", True)),
    )


def load_registry(path: str | Path | None = None) -> Registry:
    p = Path(path) if path else REGISTRY_PATH
    with p.open(encoding="utf-8") as fh:
        return parse_registry(yaml.safe_load(fh))


@lru_cache(maxsize=1)
def default_registry() -> Registry:
    return load_registry()


def get_model(model: str) -> ModelInfo:
    return default_registry().get(model)


# ----------------------------------------------------------------------------- thinking policy

THINKING_DISPLAY_VALUES = ("summarized", "omitted")
EXPERIMENT_BUDGET_TOKENS = 2048


def experiment_thinking(info: ModelInfo, display: str = "summarized") -> dict[str, Any]:
    """The `thinking` request value that turns thinking ON for `info` (the experiment's policy).

    Adaptive for every model that accepts it, with `display` only where the docs list that field
    (Opus 4.7 and later, Sonnet 5 and later, Haiku 5.5, Fable 5.x); Opus 4.6 / Sonnet 4.6 return
    summarized thinking by default. Haiku 4.5 gets manual thinking with a 2048-token budget, so
    the call needs max_tokens > 2048.
    """
    if display not in THINKING_DISPLAY_VALUES:
        raise ValueError(f"display must be one of {THINKING_DISPLAY_VALUES}")
    if info.provider != "anthropic":
        raise ValueError(f"{info.id}: OpenAI models take reasoning.effort, not `thinking`")
    if "adaptive" in info.thinking.allowed_types:
        value: dict[str, Any] = {"type": "adaptive"}
        if info.thinking.display:
            value["display"] = display
        return value
    if info.thinking.style == "budget_tokens":
        return {"type": "enabled", "budget_tokens": EXPERIMENT_BUDGET_TOKENS}
    raise ValueError(f"{info.id}: no way to request thinking (style {info.thinking.style})")


# ----------------------------------------------------------------------------- pricing


def _as_usage(usage: UsageRecord | Mapping[str, Any] | Any) -> UsageRecord:
    if isinstance(usage, UsageRecord):
        return usage
    if isinstance(usage, Mapping):
        if "input_tokens_details" in usage or "output_tokens_details" in usage:
            return UsageRecord.from_openai(usage)
        known = {k: usage[k] for k in UsageRecord.__dataclass_fields__ if k in usage}
        return UsageRecord(**known)
    return UsageRecord.from_api(usage)


def price_usd(
    model: str | ModelInfo,
    usage: UsageRecord | Mapping[str, Any] | Any,
    *,
    batch: bool | None = None,
    registry: Registry | None = None,
) -> float:
    """Cost in USD of one request.

    `usage` may be a UsageRecord, a mapping with the same keys, or an SDK `Usage` object.
    `batch` overrides `usage.batch`. A model's long-prompt rate card (Haiku 5.5; the OpenAI
    models above 272K) applies to the whole request when input + cache_creation + cache_read
    tokens exceed its threshold. A raw OpenAI usage dict is normalised first.
    """
    reg = registry or default_registry()
    info = model if isinstance(model, ModelInfo) else reg.get(model)
    u = _as_usage(usage)
    is_batch = u.batch if batch is None else batch

    p = info.prices
    if info.long_prompt_threshold is not None and u.prompt_tokens > info.long_prompt_threshold:
        assert info.long_prompt_prices is not None
        p = info.long_prompt_prices

    one_hour = min(u.cache_creation_1h_input_tokens, u.cache_creation_input_tokens)
    five_min = u.cache_creation_input_tokens - one_hour

    io_cost = u.input_tokens * p.input + u.output_tokens * p.output
    cache_cost = (
        u.cache_read_input_tokens * p.cache_read
        + five_min * p.cache_write
        + one_hour * p.cache_write_long
    )
    if is_batch:
        io_cost *= reg.batch_discount
        if reg.batch_applies_to_cache:
            cache_cost *= reg.batch_discount
    return (io_cost + cache_cost) / PER_MTOK


__all__ = [
    "EFFORT_LEVELS",
    "PROVIDERS",
    "ModelInfo",
    "Prices",
    "Registry",
    "RegistryError",
    "UnknownModelError",
    "UsageRecord",
    "default_registry",
    "experiment_thinking",
    "get_model",
    "load_registry",
    "parse_registry",
    "price_usd",
]
