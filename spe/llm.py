"""Model access layer: one metered `call()` for every provider in spe/models.yaml.

`call()` looks the model up in the registry, shapes the request with that provider's adapter
(spe/providers/), checks the provider's BudgetGuard before sending, appends a ledger line after a
response, and then checks that the response came from the requested model (and, for pinned
router entries, the pinned upstream); a swap raises ModelMismatchError after the ledger line.

Providers: `anthropic` (Messages API; key only from SPE_ANTHROPIC_API_KEY), `openai` (Responses
API; proxy-injected key or SPE_OPENAI_API_KEY), `hf` (open-weight models over an
OpenAI-compatible Chat Completions API; base URL and credential from the registry entry).
Histories are provider-native: pass the same provider's items back (see providers.History).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anthropic  # noqa: F401  (re-exported for tests and callers that classify SDK errors)

from .errors import (
    SETUP_DOC,
    APIRequestError,
    AuthError,
    InsufficientCreditError,
    LLMError,
    MissingKeyError,
    ModelMismatchError,
    ModelNotFoundError,
    NetworkError,
    RateLimitedError,
)
from .ledger import BudgetConfigError, BudgetGuard
from .providers import adapter_for
from .providers.anthropic import (
    API_BASE_URL,
    DEFAULT_MAX_TOKENS,
    ENV_API_KEY,
    STREAM_THRESHOLD_TOKENS,
    build_request,
    estimate_max_cost_usd,
    is_low_credit_error,
    make_client,
)
from .providers.base import CallResult, ToolSpec, check_returned, ledger_tags, render_tools
from .registry import ModelInfo, default_registry


def _ledger_record(
    info: ModelInfo,
    res: CallResult,
    *,
    run_id: str | None,
    tags: Any,
    effort: str | None,
    request: Mapping[str, Any],
) -> dict[str, Any]:
    u = res.usage
    rec: dict[str, Any] = {
        "run_id": run_id,
        "tags": ledger_tags(tags),
        "provider": info.provider,
        "api": info.api,
        "model": info.id,
        "response_model": res.model,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_creation_input_tokens": u.cache_creation_input_tokens,
        "cache_creation_1h_input_tokens": u.cache_creation_1h_input_tokens,
        "cache_read_input_tokens": u.cache_read_input_tokens,
        "reasoning_tokens": u.reasoning_tokens,
        "batch": False,
        "cost_usd": round(res.cost_usd, 8),
        "stop_reason": res.stop_reason,
        "stop_details": res.stop_details,
        "request_id": res.request_id,
        "latency_s": round(res.latency_s, 3),
        "effort": effort,
        "streamed": res.streamed,
    }
    if info.provider != "anthropic":
        rec["raw_status"] = res.raw_status
        rec["refusal_kind"] = res.refusal_kind
    if res.provider_flags:
        rec["provider_flags"] = res.provider_flags
    if info.provider == "hf":
        rec["request_model"] = request.get("model")
        rec["served_by"] = info.served_by
        rec["provider_returned"] = res.provider_returned
        rec["cost_usd_reported"] = res.cost_usd_reported
        rec["cost_usd_registry"] = (
            round(res.cost_usd_registry, 10) if res.cost_usd_registry is not None else None
        )
    return rec


def call(
    model: str,
    system: str | Sequence[Mapping[str, Any]] | None,
    messages: Sequence[Any],
    *,
    tools: Sequence[ToolSpec | Mapping[str, Any]] | None = None,
    effort: str | None = None,
    thinking: Mapping[str, Any] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache: bool = True,
    strict_tools: bool = False,
    run_id: str | None = None,
    tags: Mapping[str, Any] | Sequence[str] | None = None,
    guard: BudgetGuard | None = None,
    client: Any = None,
) -> CallResult:
    """Send one request to `model` and meter it.

    `messages` are provider-native history items. `tools` may be neutral ToolSpecs (rendered for
    the provider) or provider-native dicts. Sampling parameters are never caller-controlled:
    closed providers get none; hf models get the registry's explicit settings. `cache` applies to
    Anthropic only (OpenAI and the router cache automatically). The provider's budget guard (from
    the environment unless one is passed) is checked before anything is sent. A refusal is
    returned as data, never retried or rerouted.
    """
    info = default_registry().get(model)
    adapter = adapter_for(info)
    request = adapter.build_request(
        info,
        system=system,
        messages=messages,
        tools=render_tools(tools, info.api, strict=True if strict_tools else None),
        effort=effort,
        thinking=thinking,
        max_tokens=max_tokens,
        cache=cache,
    )
    guard = guard if guard is not None else BudgetGuard.from_env(provider=info.provider)
    if guard.provider != info.provider:
        raise BudgetConfigError(
            f"budget guard is for provider {guard.provider!r} but {info.id} is {info.provider!r}"
        )
    guard.check(run_id=run_id, estimate_usd=adapter.estimate_max_cost_usd(info, request))

    if client is None:
        client = adapter.make_client(info)

    # No fallbacks of any kind: a refusal is data, and silently swapping the model under test
    # would invalidate the experiment.
    res = adapter.send(info, request, client)
    res.ledger_entry = guard.ledger.append(
        _ledger_record(info, res, run_id=run_id, tags=tags, effort=effort, request=request)
    )
    check_returned(info, res)
    return res


__all__ = [
    "API_BASE_URL",
    "DEFAULT_MAX_TOKENS",
    "ENV_API_KEY",
    "SETUP_DOC",
    "STREAM_THRESHOLD_TOKENS",
    "APIRequestError",
    "AuthError",
    "CallResult",
    "InsufficientCreditError",
    "LLMError",
    "MissingKeyError",
    "ModelMismatchError",
    "ModelNotFoundError",
    "NetworkError",
    "RateLimitedError",
    "ToolSpec",
    "build_request",
    "call",
    "estimate_max_cost_usd",
    "is_low_credit_error",
    "make_client",
]
