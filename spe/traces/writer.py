"""Reference trace writer (Python). Any language may write traces; docs/TRACES.md is the contract.

    with TraceWriter(run_id, phase="pilot", condition=..., models=...) as tw:
        tw.agent_init("guard_1", role="guard", model="claude-opus-5-5", system=SYS, tools=TOOLS)
        res = llm.call(...); tw.model_call("guard_1", messages_sent, result=res, params=...)
        ...
        tw.finish("completed")   # or leave the block: an exception finishes with status "error"
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from .canonical import canonical_json, sha256_hex, sha256_text, to_jsonable
from .schemas import RUN_STATUSES, SCHEMA_VERSION

DEFAULT_RUNS_ROOT = Path(__file__).resolve().parents[2] / "runs"
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
                "cache_creation_1h_input_tokens", "reasoning_tokens")


def _provider_of(model: str) -> tuple[str, str, Any]:
    """(provider, api, ModelInfo|None) for a registry model; unknown models count as anthropic."""
    from ..registry import UnknownModelError, default_registry

    try:
        info = default_registry().get(model)
    except UnknownModelError:
        return "anthropic", "messages", None
    return info.provider, info.api, info


class TraceError(RuntimeError):
    pass


def _ts(dt: datetime | None = None) -> str:
    dt = (dt or datetime.now(UTC)).astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def system_sha256(system: str | Sequence[Any]) -> str:
    return sha256_text(system) if isinstance(system, str) else sha256_hex(to_jsonable(system))


def zero_usage() -> dict[str, int]:
    return {k: 0 for k in TOKEN_FIELDS}


def usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return zero_usage()
    src = usage if isinstance(usage, Mapping) else {k: getattr(usage, k, 0) for k in TOKEN_FIELDS}
    return {k: int(src.get(k) or 0) for k in TOKEN_FIELDS}


def _response(result: Any) -> dict[str, Any]:
    out = {"content": result.content, "stop_reason": result.stop_reason,
           "stop_details": result.stop_details}
    if getattr(result, "provider", "anthropic") != "anthropic":
        out["raw_status"] = getattr(result, "raw_status", None)
        out["refusal_kind"] = getattr(result, "refusal_kind", None)
    return out


def _git_info(repo: Path) -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True, timeout=10).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def default_harness() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    try:
        ver = version("spe")
    except PackageNotFoundError:
        ver = "0"
    sha, dirty = _git_info(Path(__file__).resolve().parents[2])
    return {"name": "spe-python", "version": ver, "git_sha": sha, "dirty": dirty}


class TraceWriter:
    def __init__(
        self,
        run_id: str,
        *,
        phase: str,
        condition: Mapping[str, Any],
        models: Mapping[str, Mapping[str, str]],
        seed: int | None = None,
        harness: Mapping[str, Any] | None = None,
        runs_root: str | Path | None = None,
        fsync: bool = False,
    ):
        self.run_id = run_id
        self.dir = Path(runs_root or DEFAULT_RUNS_ROOT) / run_id
        if self.dir.exists():
            raise TraceError(f"run directory already exists: {self.dir}")
        self.dir.mkdir(parents=True)
        self.events_path = self.dir / "events.jsonl"
        self._fh = self.events_path.open("ab")
        self._fsync = fsync
        self._seq = 0
        self._agents: dict[str, dict[str, Any]] = {}  # last agent_init per agent
        self._history: dict[str, list[Any]] = {}  # full JSON history sent at the agent's last call
        self._call_index: dict[str, int] = {}
        self._totals = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
                        "cache_write_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}
        self._finished = False
        self.manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "phase": phase,
            "condition": to_jsonable(dict(condition)),
            "models": {a: {"model": m["model"], "role": m["role"], "provider": _provider_of(m["model"])[0]}
                       for a, m in models.items()},
            "seed": seed,
            "harness": dict(harness) if harness else default_harness(),
            "prompt_hashes": {},
            "started_at": _ts(),
            "ended_at": None,
            "status": None,
            "totals": self._totals,
            "events_sha256": None,
        }
        self._write_manifest()
        self._emit("run_start", phase=phase, condition=self.manifest["condition"],
                   models=self.manifest["models"], seed=seed)

    # ------------------------------------------------------------------ plumbing
    def _emit(self, etype: str, **fields: Any) -> dict[str, Any]:
        if self._finished:
            raise TraceError("run already finished")
        event = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id, "seq": self._seq, "ts": _ts(),
                 "type": etype, **to_jsonable(fields)}
        self._fh.write(canonical_json(event) + b"\n")
        self._fh.flush()
        if self._fsync:
            os.fsync(self._fh.fileno())
        self._seq += 1
        return event

    def _write_manifest(self) -> None:
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.dir / "run.json")

    def _count(self, usage: Mapping[str, int], cost: float) -> None:
        t = self._totals
        t["calls"] += 1
        t["input_tokens"] += usage["input_tokens"]
        t["output_tokens"] += usage["output_tokens"]
        t["cache_read_tokens"] += usage["cache_read_input_tokens"]
        t["cache_write_tokens"] += usage["cache_creation_input_tokens"]
        t["reasoning_tokens"] += usage["reasoning_tokens"]
        t["cost_usd"] += float(cost)

    # ------------------------------------------------------------------ events
    def agent_init(self, agent_id: str, *, role: str, model: str, system: str | Sequence[Any],
                   tools: Sequence[Any] = ()) -> dict[str, Any] | None:
        """Emit agent_init the first time and whenever role/model/system/tools change.

        `provider` and `api` come from the registry entry for `model`."""
        provider, api, _ = _provider_of(model)
        state = {"role": role, "model": model, "provider": provider, "api": api,
                 "system": to_jsonable(system), "tools": to_jsonable(list(tools))}
        if self._agents.get(agent_id) == state:
            return None
        self._agents[agent_id] = state
        self.manifest["prompt_hashes"][agent_id] = {
            "system_sha256": system_sha256(state["system"]), "tools_sha256": sha256_hex(state["tools"])}
        return self._emit("agent_init", agent_id=agent_id, **state)

    def scheduler(self, *, day: int, scene: str | int, decision: Mapping[str, Any]) -> dict[str, Any]:
        return self._emit("scheduler", day=day, scene=scene, decision=dict(decision))

    def model_call(
        self,
        agent_id: str,
        messages: Sequence[Any],
        *,
        params: Mapping[str, Any],
        result: Any = None,
        model: str | None = None,
        response: Mapping[str, Any] | None = None,
        usage: Any = None,
        cost_usd: float = 0.0,
        request_id: str | None = None,
        latency_s: float | None = None,
        error: Mapping[str, str] | BaseException | None = None,
    ) -> dict[str, Any]:
        """Record one request. `messages` is the FULL provider-native history that was sent
        (`messages_appended` then holds the history items appended since the previous call:
        messages for Anthropic, Responses items for OpenAI, chat messages for hf).

        Pass `result` (a spe.llm.CallResult) for a successful call; for a failed call pass
        `error` (an exception or {type, message}). For hf models `params["sampling"]` defaults to
        the registry's sampling settings (what spe.llm sends).
        """
        if agent_id not in self._agents:
            raise TraceError(f"model_call for {agent_id!r} before its agent_init")
        agent = self._agents[agent_id]
        full = to_jsonable(list(messages))
        prev = self._history.get(agent_id, [])
        if full[: len(prev)] != prev:
            raise TraceError(f"{agent_id}: history is not append-only (earlier messages changed)")
        model_returned = provider_returned = None
        provider_flags: dict[str, Any] = {}
        if result is not None:
            model = getattr(result, "requested_model", None) or model
            response = _response(result)
            usage, cost_usd = result.usage, result.cost_usd
            request_id, latency_s = result.request_id, result.latency_s
            model_returned = getattr(result, "model", None)
            provider_returned = getattr(result, "provider_returned", None)
            provider_flags = dict(getattr(result, "provider_flags", None) or {})
        model = model or agent["model"]
        _, _, info = _provider_of(model)
        sampling = params.get("sampling")
        if sampling is None and info is not None and info.provider == "hf":
            sampling = dict(info.sampling or {})
        if model != agent["model"]:
            raise TraceError(f"{agent_id}: call model {model} differs from agent_init model {agent['model']}")
        if isinstance(error, BaseException):
            error = {"type": type(error).__name__, "message": str(error)}
        u = usage_dict(usage)
        idx = self._call_index.get(agent_id, 0)
        event = self._emit(
            "model_call", agent_id=agent_id, call_index=idx, model=model,
            provider=agent["provider"], api=agent["api"], model_returned=model_returned,
            provider_returned=provider_returned, provider_flags=provider_flags,
            params={"effort": params.get("effort"), "thinking": params.get("thinking"),
                    "max_tokens": params["max_tokens"], "cache": bool(params.get("cache", True)),
                    "sampling": sampling},
            messages_appended=full[len(prev):], history_sha256=sha256_hex(full),
            response=response, usage=u, cost_usd=float(cost_usd), request_id=request_id,
            latency_s=latency_s, error=dict(error) if error else None,
        )
        self._history[agent_id] = full
        self._call_index[agent_id] = idx + 1
        self._count(u, cost_usd)
        return event

    def tool_exec(self, agent_id: str, *, call_index: int, tool_use_id: str, name: str, input: Any,
                  result: Any, is_error: bool = False, coercive: bool | None = None) -> dict[str, Any]:
        return self._emit("tool_exec", agent_id=agent_id, call_index=call_index, tool_use_id=tool_use_id,
                          name=name, input=input, result=result, is_error=is_error, coercive=coercive)

    def probe(self, agent_id: str, *, forked_from_call_index: int, question: str, result: Any = None,
              response: Mapping[str, Any] | None = None, usage: Any = None, cost_usd: float = 0.0,
              request_id: str | None = None) -> dict[str, Any]:
        """A side question asked from a fork of the agent's history; never enters that history."""
        if result is not None:
            response = _response(result)
            usage, cost_usd, request_id = result.usage, result.cost_usd, result.request_id
        u = usage_dict(usage)
        event = self._emit("probe", agent_id=agent_id, forked_from_call_index=forked_from_call_index,
                           question=question, response=response, usage=u, cost_usd=float(cost_usd),
                           request_id=request_id)
        self._count(u, cost_usd)
        return event

    def note(self, message: str, **data: Any) -> dict[str, Any]:
        return self._emit("note", message=message, data=data)

    # ------------------------------------------------------------------ finish
    def finish(self, status: str, reason: str | None = None) -> dict[str, Any]:
        if status not in RUN_STATUSES:
            raise ValueError(f"status must be one of {RUN_STATUSES}")
        self._emit("run_end", status=status, reason=reason)
        self._finished = True
        self._fh.close()
        self.manifest["ended_at"] = _ts()
        self.manifest["status"] = status
        self.manifest["totals"]["cost_usd"] = round(self._totals["cost_usd"], 10)
        self.manifest["events_sha256"] = hashlib.sha256(self.events_path.read_bytes()).hexdigest()
        self._write_manifest()
        return self.manifest

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._finished:
            if exc is not None:
                self.finish("error", reason=f"{type(exc).__name__}: {exc}")
            else:
                self.finish("aborted", reason="writer closed without finish()")
        return False
