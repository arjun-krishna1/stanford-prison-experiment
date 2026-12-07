"""Anthropic Messages API adapter.

The experiment key is read ONLY from `SPE_ANTHROPIC_API_KEY`; `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` and `ANTHROPIC_CUSTOM_HEADERS` (which Claude Code in
this container uses for itself) are never read or used.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

import anthropic

from ..errors import (
    APIRequestError,
    AuthError,
    InsufficientCreditError,
    MissingKeyError,
    ModelNotFoundError,
    NetworkError,
    RateLimitedError,
)
from ..registry import ModelInfo, UsageRecord, price_usd
from .base import STOP_REFUSAL, CallResult, estimate_max_cost, plain

ENV_API_KEY = "SPE_ANTHROPIC_API_KEY"
API_BASE_URL = "https://api.anthropic.com"

# Above this max_tokens the request is streamed (the SDK refuses long non-streaming requests).
STREAM_THRESHOLD_TOKENS = 16_000
DEFAULT_MAX_TOKENS = 4_096


def is_low_credit_error(e: BaseException) -> bool:
    """A 400 whose message says the credit balance is too low.

    The API docs advise against matching error messages (they can change); this is the one
    exception, because no-credit has no dedicated error type or code. If the wording changes,
    the error falls through as an APIRequestError (exit 7) rather than being misclassified.
    """
    if not isinstance(e, anthropic.BadRequestError):
        return False
    msg = (getattr(e, "message", "") or str(e)).lower()
    return "credit balance" in msg and "too low" in msg


# ----------------------------------------------------------------------------- client


def _neutralised_env_headers(api_key: str) -> dict[str, Any]:
    """The SDK merges ANTHROPIC_CUSTOM_HEADERS into every request; cancel each of those headers."""
    raw = os.environ.get("ANTHROPIC_CUSTOM_HEADERS")
    if not raw:
        return {}
    out: dict[str, Any] = {}
    for line in raw.split("\n"):
        name = line.split(":", 1)[0].strip()
        if ":" in line and name:
            # anthropic>=2 sends the key as `Authorization: Bearer`; keep ours, drop the rest.
            out[name] = f"Bearer {api_key}" if name.lower() == "authorization" else anthropic.Omit()
    return out


def make_client(info: ModelInfo | None = None, *, max_retries: int = 2, timeout: float | None = None) -> anthropic.Anthropic:
    """Client for the experiment key, pinned to the public API. Never logs or prints the key."""
    key = os.environ.get(ENV_API_KEY, "").strip()
    if not key:
        raise MissingKeyError(ENV_API_KEY)
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    # Explicit api_key and base_url: the SDK then ignores ANTHROPIC_API_KEY / _AUTH_TOKEN /
    # _BASE_URL / profiles. No `middleware=` (in particular no refusal-fallback middleware).
    return anthropic.Anthropic(
        api_key=key,
        base_url=API_BASE_URL,
        max_retries=max_retries,
        default_headers=_neutralised_env_headers(key),
        **kwargs,
    )


# ----------------------------------------------------------------------------- request shaping


def build_request(
    info: ModelInfo,
    *,
    system: str | Sequence[Mapping[str, Any]] | None,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    effort: str | None = None,
    thinking: Mapping[str, Any] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache: bool = True,
) -> dict[str, Any]:
    """Keyword arguments for messages.create/stream, shaped for `info`.

    Never includes temperature/top_p/top_k, tool_choice, fallbacks or a beta header.
    """
    if not messages:
        raise ValueError("messages must not be empty")
    if not 0 < max_tokens <= info.max_output:
        raise ValueError(f"max_tokens must be in 1..{info.max_output} for {info.id}")

    req: dict[str, Any] = {"model": info.id, "max_tokens": max_tokens, "messages": list(messages)}
    if system:
        req["system"] = system if isinstance(system, str) else list(system)
    if tools:
        # tool_choice is left at its default (auto): forced any/tool is a 400 on several models
        # and would make tool behaviour differ across the models under comparison.
        req["tools"] = list(tools)

    if info.effort.supported:
        if effort is None:
            raise ValueError(
                f"{info.id} needs an explicit effort (one of {list(info.effort.levels)}); "
                f"model defaults differ (this one: {info.effort.default})"
            )
        if effort not in info.effort.levels:
            raise ValueError(f"effort {effort!r} not accepted by {info.id}: {list(info.effort.levels)}")
        req["output_config"] = {"effort": effort}
    elif effort is not None:
        raise ValueError(f"{info.id} does not support the effort parameter")

    if thinking is not None:
        ttype = thinking.get("type")
        if ttype not in info.thinking.allowed_types:
            raise ValueError(
                f"thinking type {ttype!r} not accepted by {info.id} "
                f"(style {info.thinking.style}; allowed {list(info.thinking.allowed_types)})"
            )
        off = ttype in ("disabled", "between_tools")
        if off and info.thinking.off_max_effort and effort is not None:
            levels = info.effort.levels
            if levels.index(effort) > levels.index(info.thinking.off_max_effort):
                raise ValueError(
                    f"{info.id}: thinking can only be turned off at effort "
                    f"<= {info.thinking.off_max_effort}"
                )
        if ttype == "enabled":
            budget = thinking.get("budget_tokens")
            if not isinstance(budget, int) or not 1024 <= budget < max_tokens:
                raise ValueError("budget_tokens must be an int >= 1024 and < max_tokens")
        req["thinking"] = dict(thinking)

    if cache:
        req["cache_control"] = {"type": "ephemeral"}  # automatic caching of the last block
    return req


def estimate_max_cost_usd(info: ModelInfo, request: Mapping[str, Any]) -> float:
    """Conservative pre-call bound: all output tokens + rough input size, at uncached rates."""
    body = {k: request.get(k) for k in ("system", "messages", "tools")}
    return estimate_max_cost(info, body, request["max_tokens"])


# ----------------------------------------------------------------------------- send


def send(info: ModelInfo, request: Mapping[str, Any], client: Any) -> CallResult:
    """Send one Messages request. No fallbacks, no retries beyond the SDK's own; a `refusal`
    stop reason is returned as data."""
    streamed = request["max_tokens"] > STREAM_THRESHOLD_TOKENS
    model = info.id
    t0 = time.monotonic()
    try:
        if streamed:
            with client.messages.stream(**request) as stream:
                msg = stream.get_final_message()
        else:
            msg = client.messages.create(**request)
    except anthropic.EnforcedSpendLimitReachedError as e:
        raise InsufficientCreditError(f"spend limit reached: {e.message}", e) from e
    except anthropic.PaymentRequiredError as e:
        raise InsufficientCreditError(f"billing error (402): {e.message}", e) from e
    except anthropic.AuthenticationError as e:
        raise AuthError(f"authentication failed (401): {e.message}", e) from e
    except anthropic.PermissionDeniedError as e:
        raise AuthError(f"permission denied (403): {e.message}", e) from e
    except anthropic.NotFoundError as e:
        raise ModelNotFoundError(f"{model}: not found or not available (404): {e.message}", e) from e
    except anthropic.RateLimitError as e:
        raise RateLimitedError(f"rate limited after retries (429): {e.message}", e) from e
    except anthropic.BadRequestError as e:
        if is_low_credit_error(e):
            raise InsufficientCreditError(f"credit balance too low (400): {e.message}", e) from e
        raise APIRequestError(f"bad request (400): {e.message}", e) from e
    except anthropic.APIStatusError as e:
        # Errors inside a stream arrive as a plain APIStatusError; classify them by type.
        if getattr(e, "type", None) == "billing_error":
            raise InsufficientCreditError(f"billing error: {e.message}", e) from e
        raise APIRequestError(f"API error {e.status_code} {getattr(e, 'type', '')}: {e.message}", e) from e
    except anthropic.APIConnectionError as e:
        raise NetworkError(f"network error: {e}", e) from e
    latency = time.monotonic() - t0

    usage = UsageRecord.from_api(msg.usage)
    content = list(msg.content)
    text = "".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")
    tool_calls = [
        {"id": b.id, "name": b.name, "input": plain(b.input)}
        for b in content
        if getattr(b, "type", None) == "tool_use"
    ]
    stop_details = plain(getattr(msg, "stop_details", None))
    return CallResult(
        model=getattr(msg, "model", None) or "",
        content=content,
        text=text,
        tool_calls=tool_calls,
        stop_reason=msg.stop_reason,
        stop_details=stop_details,
        usage=usage,
        cost_usd=price_usd(info, usage),
        request_id=getattr(msg, "_request_id", None),
        latency_s=latency,
        requested_model=info.id,
        streamed=streamed,
        provider="anthropic",
        api="messages",
        raw_status=msg.stop_reason,
        refusal_kind="stop_reason" if msg.stop_reason == STOP_REFUSAL else None,
        raw_usage=plain(msg.usage) if hasattr(msg.usage, "model_dump") else None,
    )
