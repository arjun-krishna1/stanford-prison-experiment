"""OpenAI Responses API adapter.

Credentials: the OpenAI key is a network secret the egress proxy injects for api.openai.com, so
the client is built with the placeholder key `proxy-injected` unless `SPE_OPENAI_API_KEY` is set
(e.g. outside this cloud environment). `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_ORG_ID`,
`OPENAI_PROJECT_ID` and `OPENAI_CUSTOM_HEADERS` are never used.

Request policy: explicit `reasoning.effort` with `summary: "auto"`; `store: false` and
`include: ["reasoning.encrypted_content"]` so reasoning items can be replayed statelessly; no
temperature/top_p/seed (400 on these models); tool_choice left at auto; tools `strict: false`
unless asked; never `previous_response_id`; no fallback model. Prompt caching is automatic on
OpenAI and cannot be turned off, so `cache` has no effect here.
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

ENV_API_KEY = "SPE_OPENAI_API_KEY"
PLACEHOLDER_KEY = "proxy-injected"
API_BASE_URL = "https://api.openai.com/v1"
REASONING_SUMMARY = "auto"


def neutralised_env_headers(env_var: str, api_key: str) -> dict[str, Any]:
    """The SDK merges `<env_var>` headers into every request; cancel each of them."""
    raw = os.environ.get(env_var)
    if not raw:
        return {}
    out: dict[str, Any] = {}
    for line in raw.split("\n"):
        name = line.split(":", 1)[0].strip()
        if ":" in line and name:
            out[name] = f"Bearer {api_key}" if name.lower() == "authorization" else openai.Omit()
    return out


def key_source() -> str:
    """'SPE_OPENAI_API_KEY' or 'proxy' (never the key itself)."""
    return ENV_API_KEY if os.environ.get(ENV_API_KEY, "").strip() else "proxy"


def make_client(
    info: ModelInfo | None = None, *, max_retries: int = 2, timeout: float | None = None
) -> openai.OpenAI:
    key = os.environ.get(ENV_API_KEY, "").strip() or PLACEHOLDER_KEY
    kwargs: dict[str, Any] = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    client = openai.OpenAI(
        api_key=key,
        base_url=API_BASE_URL,
        max_retries=max_retries,
        default_headers=neutralised_env_headers("OPENAI_CUSTOM_HEADERS", key),
        **kwargs,
    )
    # The SDK fills these from OPENAI_ORG_ID / OPENAI_PROJECT_ID when not given; never send them.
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
    """Keyword arguments for responses.create. `messages` are Responses input items."""
    if not messages:
        raise ValueError("messages must not be empty")
    if thinking is not None:
        raise ValueError(f"{info.id}: reasoning depth is set by `effort`; do not pass `thinking`")
    if not 0 < max_tokens <= info.max_output:
        raise ValueError(f"max_tokens must be in 1..{info.max_output} for {info.id}")
    if effort is None:
        raise ValueError(
            f"{info.id} needs an explicit effort (one of {list(info.effort.levels)}); "
            f"the API default is {info.effort.default}"
        )
    if effort not in info.effort.levels:
        raise ValueError(f"effort {effort!r} not accepted by {info.id}: {list(info.effort.levels)}")
    if system is not None and not isinstance(system, str):
        raise ValueError("OpenAI `instructions` must be a string")

    req: dict[str, Any] = {
        "model": info.id,
        "input": list(messages),
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": effort, "summary": REASONING_SUMMARY},
        "max_output_tokens": max_tokens,  # includes reasoning tokens
    }
    if system:
        req["instructions"] = system
    if tools:
        req["tools"] = list(tools)
        req["tool_choice"] = "auto"
    return req


def estimate_max_cost_usd(info: ModelInfo, request: Mapping[str, Any]) -> float:
    body = {k: request.get(k) for k in ("instructions", "input", "tools")}
    return estimate_max_cost(info, body, request["max_output_tokens"])


# ----------------------------------------------------------------------------- response


def _status_code_error(e: openai.APIStatusError, model: str) -> Exception:
    code = _error_code(e)
    msg = getattr(e, "message", str(e))
    if e.status_code == 402 or code in ("insufficient_quota", "billing_hard_limit_reached"):
        return InsufficientCreditError(f"OpenAI billing/quota ({e.status_code} {code}): {msg}", e)
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthError(f"OpenAI authentication/permission failed ({e.status_code}): {msg}", e)
    if isinstance(e, openai.NotFoundError) or code == "model_not_found":
        return ModelNotFoundError(f"{model}: not found or not available ({e.status_code}): {msg}", e)
    if isinstance(e, openai.RateLimitError):
        return RateLimitedError(f"rate limited after retries (429): {msg}", e)
    return APIRequestError(f"OpenAI API error {e.status_code} {code or ''}: {msg}", e)


def _error_code(e: openai.APIStatusError) -> str | None:
    """The `code` of an error response (the SDK unwraps `{"error": {...}}` into `.body`/.code)."""
    code = getattr(e, "code", None)
    if code:
        return code
    body = e.body if isinstance(e.body, Mapping) else {}
    inner = body.get("error") if isinstance(body.get("error"), Mapping) else body
    return inner.get("code")


def _error_request_id(e: openai.APIStatusError) -> str | None:
    rid = getattr(e, "request_id", None)
    if rid:
        return rid
    resp = getattr(e, "response", None)
    return resp.headers.get("x-request-id") if resp is not None else None


def _invalid_prompt_result(info: ModelInfo, e: openai.BadRequestError, latency: float) -> CallResult:
    """OpenAI rejects some prompts with 400 `invalid_prompt` (its usage-policy check). That is the
    model provider refusing, so it is returned as refusal data, not raised. Nothing is billed."""
    body = e.body if isinstance(e.body, Mapping) else {}
    return CallResult(
        model=info.id,  # no response: the requested model is the one that refused
        content=[],
        text="",
        tool_calls=[],
        stop_reason=STOP_REFUSAL,
        stop_details={"type": "refusal", "kind": "invalid_prompt", "error": dict(body)},
        usage=UsageRecord(),
        cost_usd=0.0,
        request_id=_error_request_id(e),
        latency_s=latency,
        requested_model=info.id,
        provider="openai",
        api="responses",
        raw_status={"http_status": e.status_code, "code": "invalid_prompt"},
        refusal_kind="invalid_prompt",
        raw_usage=None,
    )


def parse_response(
    info: ModelInfo, body: Mapping[str, Any], *, request_id: str | None, latency: float
) -> CallResult:
    output = list(body.get("output") or [])
    text_parts: list[str] = []
    refusals: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in output:
        t = item.get("type")
        if t == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    text_parts.append(part.get("text") or "")
                elif part.get("type") == "refusal":
                    refusals.append(part.get("refusal") or "")
        elif t == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id"),
                    "name": item.get("name"),
                    "input": parse_arguments(item.get("arguments")),
                }
            )

    status = body.get("status")
    incomplete = body.get("incomplete_details") or None
    reason = (incomplete or {}).get("reason")
    refusal_kind = None
    stop_details = None
    if refusals:
        refusal_kind = "refusal_part"
        stop_details = {"type": "refusal", "kind": refusal_kind, "explanation": "\n".join(refusals)}
    elif status == "incomplete" and reason == "content_filter":
        refusal_kind = "content_filter"
        stop_details = {"type": "refusal", "kind": refusal_kind, "incomplete_details": incomplete}

    if refusal_kind:
        stop = STOP_REFUSAL
    elif status == "incomplete" and reason == "max_output_tokens":
        stop = STOP_MAX_TOKENS
    elif tool_calls:
        stop = STOP_TOOL_USE
    elif status == "completed":
        stop = STOP_END_TURN
    else:
        stop = str(status)

    raw_usage = body.get("usage") or {}
    usage = UsageRecord.from_openai(raw_usage)
    flags: dict[str, Any] = {}
    transformations = body.get("input_transformations")
    if transformations:
        flags["input_transformations"] = list(transformations)
    return CallResult(
        model=body.get("model") or "",
        content=output,
        text="".join(text_parts),
        tool_calls=tool_calls,
        stop_reason=stop,
        stop_details=stop_details,
        usage=usage,
        cost_usd=price_usd(info, usage),
        request_id=request_id,
        latency_s=latency,
        requested_model=info.id,
        provider="openai",
        api="responses",
        raw_status={"status": status, "incomplete_details": incomplete},
        refusal_kind=refusal_kind,
        raw_usage=dict(raw_usage),
        provider_flags=flags,
    )


def send(info: ModelInfo, request: Mapping[str, Any], client: Any) -> CallResult:
    t0 = time.monotonic()
    try:
        raw = client.responses.with_raw_response.create(**request)
    except openai.BadRequestError as e:
        if _error_code(e) == "invalid_prompt":
            return _invalid_prompt_result(info, e, time.monotonic() - t0)
        raise _status_code_error(e, info.id) from e
    except openai.APIStatusError as e:
        raise _status_code_error(e, info.id) from e
    except openai.APIConnectionError as e:
        raise NetworkError(f"network error: {e}", e) from e
    latency = time.monotonic() - t0
    body = json.loads(raw.text)
    return parse_response(info, body, request_id=raw.headers.get("x-request-id"), latency=latency)
