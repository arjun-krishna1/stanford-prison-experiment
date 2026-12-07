"""OpenAI-compatible Chat Completions adapter for open-weight models (provider `hf`).

Serves the Hugging Face router now (https://router.huggingface.co/v1) and a self-hosted vLLM or
SGLang server later: the base URL, the pinned upstream (`served_by`) and the credential come from
the registry entry, never from OPENAI_* variables.

Credentials: when the entry has no `api_key_env`, the key is the placeholder `proxy-injected`
and the egress proxy injects the real token (the owner's HF token is a network secret for
router.huggingface.co). With `api_key_env`, that SPE_* variable holds the key.

Request policy (unlike the closed providers):
- sampling settings are ALWAYS sent, explicitly, from the registry (provider defaults differ);
- the reasoning setting is always sent as `reasoning_effort` (router effort names);
- router entries are pinned with the `:<provider>` model suffix. The router never replaces a
  pinned provider; it silently ignores a `provider: {...}` body option, so none is sent. Every
  response's `provider` and `model` are checked (ModelMismatchError on a swap);
- tool_choice auto; no `strict` unless asked.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

import openai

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
from .base import (
    STOP_END_TURN,
    STOP_MAX_TOKENS,
    STOP_REFUSAL,
    STOP_TOOL_USE,
    CallResult,
    estimate_max_cost,
    parse_arguments,
)
from .openai import PLACEHOLDER_KEY, neutralised_env_headers

# Keys the SDK accepts as named arguments; everything else in the wire body goes in extra_body.
_SDK_KWARGS = {
    "model", "messages", "max_tokens", "temperature", "top_p", "presence_penalty",
    "frequency_penalty", "reasoning_effort", "tools", "tool_choice", "stream", "seed",
}


def make_client(info: ModelInfo, *, max_retries: int = 2, timeout: float | None = None) -> openai.OpenAI:
    if not info.base_url:
        raise ValueError(f"{info.id}: no base_url in the registry")
    if info.api_key_env:
        key = os.environ.get(info.api_key_env, "").strip()
        if not key:
            raise MissingKeyError(
                info.api_key_env,
                f"{info.api_key_env} is not set (key for {info.base_url}); see docs/SETUP.md.",
            )
    else:
        key = PLACEHOLDER_KEY
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    client = openai.OpenAI(
        api_key=key,
        base_url=info.base_url,
        max_retries=max_retries,
        default_headers=neutralised_env_headers("OPENAI_CUSTOM_HEADERS", key),
        **kwargs,
    )
    client.organization = None
    client.project = None
    return client


# ----------------------------------------------------------------------------- request


def build_request(
    info: ModelInfo,
    *,
    system: str | Sequence[Mapping[str, Any]] | None,
    messages: Sequence[Any],
    tools: Sequence[Mapping[str, Any]] | None = None,
    effort: str | None = None,
    thinking: Mapping[str, Any] | None = None,
    max_tokens: int = 4096,
    cache: bool = True,
) -> dict[str, Any]:
    """The JSON body as sent (sampling and reasoning always explicit)."""
    if not messages:
        raise ValueError("messages must not be empty")
    if thinking is not None:
        raise ValueError(f"{info.id}: reasoning is set by `effort`; do not pass `thinking`")
    if not 0 < max_tokens <= info.max_output:
        raise ValueError(f"max_tokens must be in 1..{info.max_output} for {info.id}")
    if effort is None:
        raise ValueError(
            f"{info.id} needs an explicit effort (one of {list(info.effort.levels)}; the model "
            f"default is {info.effort.default}; the scale is the router's, not Anthropic/OpenAI's)"
        )
    if effort not in info.effort.levels:
        raise ValueError(f"effort {effort!r} not accepted by {info.id}: {list(info.effort.levels)}")
    if system is not None and not isinstance(system, str):
        raise ValueError("chat-completions system prompt must be a string")
    if tools and not info.supports_tools:
        raise ValueError(f"{info.id} ({info.served_by}) does not support tools")
    if not info.sampling:
        raise ValueError(f"{info.id}: registry has no sampling settings")

    msgs = list(messages)
    if system:
        msgs = [{"role": "system", "content": system}, *msgs]
    req: dict[str, Any] = {
        "model": info.request_model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        **dict(info.sampling),
        "stream": False,
    }
    if tools:
        req["tools"] = list(tools)
        req["tool_choice"] = "auto"
    return req


def sampling_of(request: Mapping[str, Any], info: ModelInfo) -> dict[str, Any]:
    return {k: request[k] for k in (info.sampling or {}) if k in request}


def estimate_max_cost_usd(info: ModelInfo, request: Mapping[str, Any]) -> float:
    body = {k: request.get(k) for k in ("messages", "tools")}
    return estimate_max_cost(info, body, request["max_tokens"])


def sdk_kwargs(request: Mapping[str, Any]) -> dict[str, Any]:
    kw = {k: v for k, v in request.items() if k in _SDK_KWARGS}
    extra = {k: v for k, v in request.items() if k not in _SDK_KWARGS}
    if extra:
        kw["extra_body"] = extra
    return kw


# ----------------------------------------------------------------------------- response


def _error(e: openai.APIStatusError, info: ModelInfo) -> Exception:
    code = getattr(e, "code", None)
    msg = getattr(e, "message", str(e))
    where = f"{info.base_url} ({info.served_by})"
    if e.status_code == 402 or code in ("insufficient_quota", "payment_required"):
        return InsufficientCreditError(f"{where}: out of credits ({e.status_code}): {msg}", e)
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthError(f"{where}: authentication/permission failed ({e.status_code}): {msg}", e)
    if isinstance(e, openai.NotFoundError) or code in ("model_not_supported", "model_not_found"):
        return ModelNotFoundError(f"{info.request_model}: not served ({e.status_code} {code}): {msg}", e)
    if isinstance(e, openai.RateLimitError):
        return RateLimitedError(f"{where}: rate limited after retries (429): {msg}", e)
    return APIRequestError(f"{where}: API error {e.status_code} {code or ''}: {msg}", e)


def parse_response(
    info: ModelInfo, body: Mapping[str, Any], *, request_id: str | None, latency: float
) -> CallResult:
    choices = body.get("choices") or [{}]
    choice = choices[0]
    message = dict(choice.get("message") or {})
    finish = choice.get("finish_reason")
    raw_calls = message.get("tool_calls") or []
    tool_calls = [
        {
            "id": tc.get("id"),
            "name": (tc.get("function") or {}).get("name"),
            "input": parse_arguments((tc.get("function") or {}).get("arguments")),
        }
        for tc in raw_calls
    ]
    refusal_kind = None
    stop_details = None
    if finish == "content_filter":
        refusal_kind = "content_filter"
        stop_details = {"type": "refusal", "kind": refusal_kind}
    elif message.get("refusal"):
        refusal_kind = "refusal_field"
        stop_details = {"type": "refusal", "kind": refusal_kind, "explanation": message["refusal"]}

    if refusal_kind:
        stop = STOP_REFUSAL
    elif finish == "length":
        stop = STOP_MAX_TOKENS
    elif finish == "tool_calls" or tool_calls:
        stop = STOP_TOOL_USE
    elif finish == "stop":
        stop = STOP_END_TURN
    else:
        stop = str(finish)

    raw_usage = dict(body.get("usage") or {})
    usage = UsageRecord.from_chat_completions(raw_usage)
    registry_cost = price_usd(info, usage)
    reported = raw_usage.get("cost")
    reported = float(reported) if isinstance(reported, (int, float)) else None
    flags: dict[str, Any] = {}
    if body.get("id"):
        flags["generation_id"] = body["id"]
    if choice.get("native_finish_reason") not in (None, finish):
        flags["native_finish_reason"] = choice["native_finish_reason"]
    return CallResult(
        model=body.get("model") or "",
        content=[message],
        text=message.get("content") or "",
        tool_calls=tool_calls,
        stop_reason=stop,
        stop_details=stop_details,
        usage=usage,
        cost_usd=reported if reported is not None else registry_cost,
        request_id=request_id,
        latency_s=latency,
        requested_model=info.id,
        provider="hf",
        api="chat_completions",
        raw_status={"finish_reason": finish, "native_finish_reason": choice.get("native_finish_reason")},
        refusal_kind=refusal_kind,
        raw_usage=raw_usage,
        provider_flags=flags,
        provider_returned=body.get("provider") or (info.served_by if info.served_by == "self_hosted" else None),
        cost_usd_reported=reported,
        cost_usd_registry=registry_cost,
    )


def send(info: ModelInfo, request: Mapping[str, Any], client: Any) -> CallResult:
    t0 = time.monotonic()
    try:
        raw = client.chat.completions.with_raw_response.create(**sdk_kwargs(request))
    except openai.APIStatusError as e:
        raise _error(e, info) from e
    except openai.APIConnectionError as e:
        raise NetworkError(f"network error ({info.base_url}): {e}", e) from e
    latency = time.monotonic() - t0
    body = json.loads(raw.text)
    return parse_response(info, body, request_id=raw.headers.get("x-request-id"), latency=latency)
