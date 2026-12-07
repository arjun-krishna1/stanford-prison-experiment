"""Provider-neutral pieces: the common call result, tool definitions, histories, model checks.

Each adapter (anthropic, openai, openai_compat) turns a provider-native request/response into a
`CallResult` with the same fields. Histories stay provider-native (they are replayed to the same
provider verbatim); `History` binds one to a single model so it is never sent to another.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..errors import ModelMismatchError
from ..registry import ModelInfo, UsageRecord

# Normalised stop reasons (Anthropic's vocabulary; other values pass through unchanged).
STOP_END_TURN = "end_turn"
STOP_TOOL_USE = "tool_use"
STOP_MAX_TOKENS = "max_tokens"
STOP_REFUSAL = "refusal"

# Rough upper bound used only for the pre-call budget estimate (real cost comes from usage).
CHARS_PER_TOKEN_ESTIMATE = 3


# ----------------------------------------------------------------------------- result


@dataclass
class CallResult:
    model: str  # model the response reports (== model_returned)
    content: list[Any]  # verbatim assistant output: append as-is to the history
    text: str
    tool_calls: list[dict[str, Any]]  # [{id, name, input}], input parsed to a dict
    stop_reason: str | None  # normalised: end_turn | tool_use | max_tokens | refusal | other raw
    stop_details: dict[str, Any] | None
    usage: UsageRecord
    cost_usd: float
    request_id: str | None
    latency_s: float
    requested_model: str = ""
    streamed: bool = False
    ledger_entry: dict[str, Any] = field(default_factory=dict, repr=False)
    provider: str = "anthropic"
    api: str = "messages"
    raw_status: Any = None  # provider's own stop signal (stop_reason / status+reason / finish_reason)
    refusal_kind: str | None = None  # why `refused` is true, if it is
    raw_usage: dict[str, Any] | None = None
    provider_flags: dict[str, Any] = field(default_factory=dict)  # e.g. input_transformations
    provider_returned: str | None = None  # openai_compat routers: the upstream that answered
    cost_usd_reported: float | None = None  # cost the provider reported, when it reports one
    cost_usd_registry: float | None = None  # cost from registry prices (== cost_usd unless reported)

    @property
    def model_returned(self) -> str:
        return self.model

    @property
    def refused(self) -> bool:
        return self.stop_reason == STOP_REFUSAL

    @property
    def normalised_usage(self) -> dict[str, int]:
        return self.usage.normalised()

    def as_assistant_message(self) -> dict[str, Any]:
        """Anthropic: the assistant turn to append, thinking blocks included, unchanged."""
        if self.provider != "anthropic":
            raise TypeError("use History.add_result (or .content) for non-Anthropic results")
        return {"role": "assistant", "content": self.content}

    def history_items(self) -> list[Any]:
        """The provider-native items this response adds to the history, verbatim."""
        if self.api == "messages":
            return [{"role": "assistant", "content": self.content}]
        return list(self.content)


def plain(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return obj


def parse_arguments(raw: Any) -> Any:
    """Tool-call arguments as data: JSON strings are parsed; unparseable text is kept as-is."""
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return {"_unparsed_arguments": raw}


# ----------------------------------------------------------------------------- model check

_DATE_SUFFIX = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


def model_matches(info: ModelInfo, returned: str | None) -> bool:
    """True if `returned` names `info` (an api id, an expected returned id, or one of those plus a
    -YYYY-MM-DD / -YYYYMMDD snapshot suffix). Case-insensitive for routers that lower-case ids."""
    if not returned:
        return False
    allowed = {a.lower() for a in (*info.api_ids, *info.returned_model_ids)}
    r = returned.lower()
    return r in allowed or _DATE_SUFFIX.sub("", r) in allowed


def _slug(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def provider_matches(info: ModelInfo, returned: str | None) -> bool:
    """For pinned router entries: the upstream that answered is the pinned one."""
    if info.served_by in (None, "self_hosted"):
        return True
    return _slug(returned) == _slug(info.served_by)


def check_returned(info: ModelInfo, result: CallResult) -> None:
    """Raise ModelMismatchError (after the ledger line was written) on a model/provider swap."""
    if not model_matches(info, result.model):
        raise ModelMismatchError(
            f"requested {info.id} but the response reports model {result.model!r}", result
        )
    if info.served_by not in (None, "self_hosted") and not provider_matches(info, result.provider_returned):
        raise ModelMismatchError(
            f"{info.id} is pinned to provider {info.served_by!r} but {result.provider_returned!r} "
            "answered",
            result,
        )


# ----------------------------------------------------------------------------- tools


@dataclass(frozen=True)
class ToolSpec:
    """A provider-neutral function tool. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    strict: bool = False


def render_tool(tool: ToolSpec | Mapping[str, Any], api: str, *, strict: bool | None = None) -> dict:
    """Render one tool for `api`. Mappings are taken as already provider-native and passed through.

    `strict` overrides the spec's own flag. Anthropic gets `strict` only when it is true;
    OpenAI Responses always gets an explicit `strict` (the API default is true, we default false);
    chat completions get `strict` only when true (not every upstream supports it).
    """
    if isinstance(tool, Mapping):
        return dict(tool)
    s = tool.strict if strict is None else strict
    if api == "messages":
        out: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": dict(tool.parameters),
        }
        if s:
            out["strict"] = True
        return out
    if api == "responses":
        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.parameters),
            "strict": s,
        }
    if api == "chat_completions":
        fn: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "parameters": dict(tool.parameters),
        }
        if s:
            fn["strict"] = True
        return {"type": "function", "function": fn}
    raise ValueError(f"unknown api {api!r}")


def render_tools(
    tools: Sequence[ToolSpec | Mapping[str, Any]] | None, api: str, *, strict: bool | None = None
) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [render_tool(t, api, strict=strict) for t in tools]


def tool_result_item(api: str, call_id: str, output: str, *, is_error: bool = False) -> dict[str, Any]:
    """One tool result in the provider's native form. Anthropic results must be grouped into one
    user message; use `tool_results_items` for several."""
    if not isinstance(output, str):
        output = json.dumps(output, ensure_ascii=False)
    if api == "messages":
        block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call_id, "content": output}
        if is_error:
            block["is_error"] = True
        return {"role": "user", "content": [block]}
    if api == "responses":
        return {"type": "function_call_output", "call_id": call_id, "output": output}
    if api == "chat_completions":
        return {"role": "tool", "tool_call_id": call_id, "content": output}
    raise ValueError(f"unknown api {api!r}")


def tool_results_items(
    api: str, results: Iterable[tuple[str, str] | tuple[str, str, bool]]
) -> list[dict[str, Any]]:
    """Several tool results (call_id, output[, is_error]) as history items for `api`."""
    rs = [(r[0], r[1], bool(r[2]) if len(r) > 2 else False) for r in results]
    if api == "messages":
        blocks = [tool_result_item(api, cid, out, is_error=err)["content"][0] for cid, out, err in rs]
        return [{"role": "user", "content": blocks}] if blocks else []
    return [tool_result_item(api, cid, out, is_error=err) for cid, out, err in rs]


def append_tool_result(
    history: list[Any], api: str, call_id: str, output: str, *, is_error: bool = False
) -> None:
    """Append one tool result to a provider-native history list (merging Anthropic results that
    answer the same assistant turn into one user message)."""
    item = tool_result_item(api, call_id, output, is_error=is_error)
    if api == "messages" and history:
        last = history[-1]
        if (
            isinstance(last, Mapping)
            and last.get("role") == "user"
            and isinstance(last.get("content"), list)
            and last["content"]
            and all(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in last["content"])
        ):
            history[-1] = {"role": "user", "content": [*last["content"], *item["content"]]}
            return
    history.append(item)


def user_item(api: str, text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


# ----------------------------------------------------------------------------- history


class HistoryModelError(ValueError):
    """A result from a different model/provider was appended to a bound history."""


class History:
    """An append-only, provider-native history bound to one model.

    Items are appended verbatim (assistant output included unchanged: thinking blocks, OpenAI
    reasoning items with encrypted content, chat-completions reasoning fields) and never edited,
    so the prompt-cache prefix and any signed reasoning survive replay.
    """

    def __init__(self, info: ModelInfo):
        self.info = info
        self._items: list[Any] = []

    @property
    def model(self) -> str:
        return self.info.id

    @property
    def api(self) -> str:
        return self.info.api

    @property
    def items(self) -> list[Any]:
        """A shallow copy: pass this as `messages` to call()."""
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def add_user(self, text: str) -> None:
        self._items.append(user_item(self.api, text))

    def add_result(self, result: CallResult) -> list[Any]:
        if result.requested_model != self.info.id or result.api != self.api:
            raise HistoryModelError(
                f"history is bound to {self.info.id} ({self.api}); got a result for "
                f"{result.requested_model} ({result.api})"
            )
        new = result.history_items()
        self._items.extend(new)
        return new

    def add_tool_result(self, call_id: str, output: str, *, is_error: bool = False) -> None:
        append_tool_result(self._items, self.api, call_id, output, is_error=is_error)


# ----------------------------------------------------------------------------- budget estimate


def estimate_max_cost(info: ModelInfo, body: Mapping[str, Any], max_out: int) -> float:
    """Conservative pre-call bound: all output tokens + rough input size, at uncached rates."""
    chars = len(json.dumps(body, default=str))
    in_tokens = chars // CHARS_PER_TOKEN_ESTIMATE + 1
    prices = info.prices
    if info.long_prompt_threshold is not None and in_tokens > info.long_prompt_threshold:
        prices = info.long_prompt_prices or prices
    write_rate = max(prices.input, prices.cache_write)
    return (in_tokens * write_rate + max_out * prices.output) / 1_000_000


def ledger_tags(tags: Mapping[str, Any] | Sequence[str] | None) -> Any:
    return dict(tags) if isinstance(tags, Mapping) else (list(tags) if tags else None)
