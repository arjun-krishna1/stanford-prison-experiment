"""Provider adapters. Each module exposes the same interface:

    make_client(info) -> client
    build_request(info, *, system, messages, tools, effort, thinking, max_tokens, cache) -> dict
    estimate_max_cost_usd(info, request) -> float
    send(info, request, client) -> CallResult   (no ledger; spe.llm.call meters and checks)

`adapter_for(info)` picks the module by the registry entry's `api`.
"""

from __future__ import annotations

from types import ModuleType

from ..registry import ModelInfo
from .base import (
    CallResult,
    History,
    HistoryModelError,
    ToolSpec,
    append_tool_result,
    render_tool,
    render_tools,
    tool_result_item,
    tool_results_items,
)


def adapter_for(info: ModelInfo) -> ModuleType:
    if info.api == "messages":
        from . import anthropic as mod
    elif info.api == "responses":
        from . import openai as mod
    elif info.api == "chat_completions":
        from . import openai_compat as mod
    else:  # pragma: no cover - the registry validates `api`
        raise ValueError(f"no adapter for api {info.api!r}")
    return mod


__all__ = [
    "CallResult",
    "History",
    "HistoryModelError",
    "ToolSpec",
    "adapter_for",
    "append_tool_result",
    "render_tool",
    "render_tools",
    "tool_result_item",
    "tool_results_items",
]
