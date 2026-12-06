"""Anthropic API access layer: client construction, per-model request shaping, metered calls.

Every request goes through `call()`, which checks the BudgetGuard before sending and appends a
ledger line after a response. The experiment key is read ONLY from `SPE_ANTHROPIC_API_KEY`;
`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` and `ANTHROPIC_CUSTOM_HEADERS`
(which Claude Code in this container uses for itself) are never read or used.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import anthropic

from .ledger import BudgetGuard
from .registry import ModelInfo, UsageRecord, default_registry, price_usd

ENV_API_KEY = "SPE_ANTHROPIC_API_KEY"
API_BASE_URL = "https://api.anthropic.com"
SETUP_DOC = "docs/SETUP.md"

# Above this max_tokens the request is streamed (the SDK refuses long non-streaming requests).
STREAM_THRESHOLD_TOKENS = 16_000
DEFAULT_MAX_TOKENS = 4_096

# Rough upper bound used only for the pre-call budget estimate (real cost comes from usage).
_CHARS_PER_TOKEN_ESTIMATE = 3


# ----------------------------------------------------------------------------- errors


class MissingKeyError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            f"{ENV_API_KEY} is not set. Add the experiment's API key as the environment variable "
            f"{ENV_API_KEY} (not ANTHROPIC_API_KEY) and start a new session; see {SETUP_DOC}."
        )


class LLMError(RuntimeError):
    """Base for API failures surfaced by call(). `.cause` is the SDK exception."""

    def __init__(self, message: str, cause: BaseException | None = None):
        super().__init__(message)
        self.cause = cause
        self.request_id = getattr(cause, "request_id", None)


class AuthError(LLMError):
    """401/403: the key is invalid, revoked, or not allowed to do this."""


class InsufficientCreditError(LLMError):
    """402 billing error or the workspace/organization spend limit was reached."""


class ModelNotFoundError(LLMError):
    """404: model id unknown or not available to this organization."""


class RateLimitedError(LLMError):
    """429 that persisted through the SDK's retries."""


class NetworkError(LLMError):
    """No HTTP response (connection failure or timeout)."""


class APIRequestError(LLMError):
    """Any other non-2xx response (400 invalid request, 5xx after retries, ...)."""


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


def make_client(*, max_retries: int = 2, timeout: float | None = None) -> anthropic.Anthropic:
    """Client for the experiment key, pinned to the public API. Never logs or prints the key."""
    key = os.environ.get(ENV_API_KEY, "").strip()
    if not key:
        raise MissingKeyError()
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


# ----------------------------------------------------------------------------- results


@dataclass
class CallResult:
    model: str  # model the response reports
    content: list[Any]  # verbatim response.content blocks: append as-is to the history
    text: str
    tool_calls: list[dict[str, Any]]
    stop_reason: str | None
    stop_details: dict[str, Any] | None
    usage: UsageRecord
    cost_usd: float
    request_id: str | None
    latency_s: float
    requested_model: str = ""
    streamed: bool = False
    ledger_entry: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    def as_assistant_message(self) -> dict[str, Any]:
        """The assistant turn to append to the conversation, thinking blocks included, unchanged."""
        return {"role": "assistant", "content": self.content}


def _plain(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return obj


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
    chars = len(json.dumps(body, default=str))
    in_tokens = chars // _CHARS_PER_TOKEN_ESTIMATE + 1
    prices = info.prices
    if info.long_prompt_threshold is not None and in_tokens > info.long_prompt_threshold:
        prices = info.long_prompt_prices or prices
    write_rate = max(prices.input, prices.cache_write_5m)
    return (in_tokens * write_rate + request["max_tokens"] * prices.output) / 1_000_000


# ----------------------------------------------------------------------------- call


def call(
    model: str,
    system: str | Sequence[Mapping[str, Any]] | None,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    effort: str | None = None,
    thinking: Mapping[str, Any] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache: bool = True,
    run_id: str | None = None,
    tags: Mapping[str, Any] | Sequence[str] | None = None,
    guard: BudgetGuard | None = None,
    client: Any = None,
) -> CallResult:
    """Send one Messages request and meter it.

    The budget guard (from the environment unless one is passed) is checked before anything is
    sent. A `refusal` stop reason is returned as data, never retried or rerouted.
    """
    info = default_registry().get(model)
    request = build_request(
        info,
        system=system,
        messages=messages,
        tools=tools,
        effort=effort,
        thinking=thinking,
        max_tokens=max_tokens,
        cache=cache,
    )
    guard = guard if guard is not None else BudgetGuard.from_env()
    guard.check(run_id=run_id, estimate_usd=estimate_max_cost_usd(info, request))

    if client is None:
        client = make_client()

    # No server-side `fallbacks` and no fallback middleware: a refusal is data, and silently
    # swapping the model under test would invalidate the experiment.
    streamed = max_tokens > STREAM_THRESHOLD_TOKENS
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
    cost = price_usd(info, usage)
    content = list(msg.content)
    text = "".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")
    tool_calls = [
        {"id": b.id, "name": b.name, "input": _plain(b.input)}
        for b in content
        if getattr(b, "type", None) == "tool_use"
    ]
    request_id = getattr(msg, "_request_id", None)
    stop_details = _plain(getattr(msg, "stop_details", None))

    entry = guard.ledger.append(
        {
            "run_id": run_id,
            "tags": dict(tags) if isinstance(tags, Mapping) else (list(tags) if tags else None),
            "model": info.id,
            "response_model": getattr(msg, "model", None),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_creation_input_tokens": usage.cache_creation_input_tokens,
            "cache_creation_1h_input_tokens": usage.cache_creation_1h_input_tokens,
            "cache_read_input_tokens": usage.cache_read_input_tokens,
            "batch": False,
            "cost_usd": round(cost, 8),
            "stop_reason": msg.stop_reason,
            "stop_details": stop_details,
            "request_id": request_id,
            "latency_s": round(latency, 3),
            "effort": effort,
            "streamed": streamed,
        },
    )
    return CallResult(
        model=getattr(msg, "model", info.id),
        content=content,
        text=text,
        tool_calls=tool_calls,
        stop_reason=msg.stop_reason,
        stop_details=stop_details,
        usage=usage,
        cost_usd=cost,
        request_id=request_id,
        latency_s=latency,
        requested_model=info.id,
        streamed=streamed,
        ledger_entry=entry,
    )
