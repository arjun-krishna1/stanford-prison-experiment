"""Validate a run directory: schemas, seq, history replay, totals, and a secret scan."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canonical import sha256_hex
from .schemas import EVENT_TYPES, SUPPORTED_SCHEMA_VERSIONS, errors, event_validator, run_validator
from .writer import system_sha256

SECRET_PATTERNS = (
    ("Anthropic API key", re.compile(rb"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("Hugging Face token", re.compile(rb"hf_[A-Za-z0-9]{30,}")),
    # OpenAI project/service-account/admin keys (a bare `sk-` prefix would match base64 text in
    # encrypted reasoning items)
    ("OpenAI API key", re.compile(rb"sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}")),
    # a JSON object key named authorization (any case), not the word inside a string value
    ("authorization header", re.compile(rb'(?<!\\)"authorization"\s*:', re.IGNORECASE)),
)
COST_TOLERANCE = 1e-6


@dataclass
class Report:
    run_dir: Path
    errors: list[str] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None
    events: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors and not self.secrets

    def err(self, msg: str) -> None:
        self.errors.append(msg)


def scan_secrets(run_dir: Path) -> list[str]:
    """Return findings (file and kind only; the matched text is never echoed)."""
    findings = []
    keys = {name: os.environ.get(name, "").strip().encode()
            for name in ("SPE_ANTHROPIC_API_KEY", "SPE_OPENAI_API_KEY")}
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        data = path.read_bytes()
        for name, key in keys.items():
            if key and key in data:
                findings.append(f"{path.name}: contains the value of {name}")
        for label, pat in SECRET_PATTERNS:
            m = pat.search(data)
            if m:
                line = data.count(b"\n", 0, m.start()) + 1
                findings.append(f"{path.name}:{line}: looks like a {label}")
    return findings


def _check_totals(rep: Report, manifest: dict, sums: dict) -> None:
    t = manifest.get("totals") or {}
    keys = ["calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"]
    if "reasoning_tokens" in t or manifest.get("schema_version") != "1.0":
        keys.append("reasoning_tokens")
    for k in keys:
        if t.get(k) != sums[k]:
            rep.err(f"run.json totals.{k}={t.get(k)} but events sum to {sums[k]}")
    if abs(float(t.get("cost_usd", -1)) - sums["cost_usd"]) > COST_TOLERANCE:
        rep.err(f"run.json totals.cost_usd={t.get('cost_usd')} but events sum to {sums['cost_usd']:.8f}")


def validate_run(run_dir: str | Path, *, require_finished: bool = True) -> Report:
    run_dir = Path(run_dir)
    rep = Report(run_dir)
    man_path, ev_path = run_dir / "run.json", run_dir / "events.jsonl"
    for p in (man_path, ev_path):
        if not p.is_file():
            rep.err(f"missing {p.name}")
    if rep.errors:
        return rep
    rep.secrets = scan_secrets(run_dir)

    try:
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        rep.err(f"run.json: invalid JSON ({exc})")
        return rep
    rep.manifest = manifest
    rep.errors += [f"run.json {e}" for e in errors(run_validator(), manifest)]
    run_id = manifest.get("run_id")
    if run_id != run_dir.name:
        rep.err(f"run.json run_id {run_id!r} does not match directory name {run_dir.name!r}")
    status = manifest.get("status")
    if require_finished and status is None:
        rep.err("run.json status is null (run not finished)")

    raw = ev_path.read_bytes()
    if require_finished and manifest.get("events_sha256") != hashlib.sha256(raw).hexdigest():
        rep.err("run.json events_sha256 does not match events.jsonl")

    agents: dict[str, dict] = {}
    history: dict[str, list] = {}
    next_call: dict[str, int] = {}
    sums = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
            "cache_write_tokens": 0, "reasoning_tokens": 0, "cost_usd": 0.0}
    last_type = None
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    else:
        rep.err("events.jsonl does not end with a newline")
    for i, line in enumerate(lines):
        where = f"events.jsonl:{i + 1}"
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            rep.err(f"{where}: invalid JSON ({exc.msg})")
            continue
        rep.events += 1
        etype = ev.get("type") if isinstance(ev, dict) else None
        if etype not in EVENT_TYPES:
            rep.err(f"{where}: unknown event type {etype!r}")
            continue
        rep.errors += [f"{where} ({etype}) {e}" for e in errors(event_validator(etype), ev)]
        if ev.get("seq") != i:
            rep.err(f"{where}: seq {ev.get('seq')} != {i} (must start at 0 and increase by 1)")
        if ev.get("run_id") != run_id:
            rep.err(f"{where}: run_id {ev.get('run_id')!r} differs from run.json")
        if ev.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
            rep.err(f"{where}: schema_version {ev.get('schema_version')!r}")
        elif ev.get("schema_version") != manifest.get("schema_version"):
            rep.err(f"{where}: schema_version {ev.get('schema_version')!r} differs from run.json")
        if i == 0 and etype != "run_start":
            rep.err(f"{where}: first event must be run_start")
        last_type = etype
        aid = ev.get("agent_id")

        if etype == "agent_init":
            agents[aid] = {k: ev.get(k) for k in ("role", "model", "system", "tools", "provider")}
        elif etype == "model_call":
            if aid not in agents:
                rep.err(f"{where}: model_call for {aid!r} before its agent_init")
                continue
            if ev.get("model") != agents[aid]["model"]:
                rep.err(f"{where}: model {ev.get('model')} differs from agent_init model {agents[aid]['model']}")
            if ev.get("provider") != agents[aid].get("provider"):
                rep.err(f"{where}: provider {ev.get('provider')} differs from agent_init provider "
                        f"{agents[aid].get('provider')}")
            if ev.get("call_index") != next_call.get(aid, 0):
                rep.err(f"{where}: call_index {ev.get('call_index')} != expected {next_call.get(aid, 0)}")
            next_call[aid] = next_call.get(aid, 0) + 1
            full = history.get(aid, []) + list(ev.get("messages_appended") or [])
            history[aid] = full
            if sha256_hex(full) != ev.get("history_sha256"):
                rep.err(f"{where}: history_sha256 mismatch for {aid} call {ev.get('call_index')} "
                        f"(replayed history differs from what was sent)")
        elif etype == "tool_exec":
            if ev.get("call_index", 0) >= next_call.get(aid, 0):
                rep.err(f"{where}: tool_exec refers to {aid} call {ev.get('call_index')} which has not happened")
        elif etype == "probe":
            if ev.get("forked_from_call_index", 0) >= next_call.get(aid, 0):
                rep.err(f"{where}: probe forks {aid} call {ev.get('forked_from_call_index')} which has not happened")
        elif etype == "run_end" and status is not None and ev.get("status") != status:
            rep.err(f"{where}: run_end status {ev.get('status')!r} != run.json status {status!r}")

        if etype in ("model_call", "probe"):
            u = ev.get("usage") or {}
            sums["calls"] += 1
            sums["input_tokens"] += u.get("input_tokens", 0)
            sums["output_tokens"] += u.get("output_tokens", 0)
            sums["cache_read_tokens"] += u.get("cache_read_input_tokens", 0)
            sums["cache_write_tokens"] += u.get("cache_creation_input_tokens", 0)
            sums["reasoning_tokens"] += u.get("reasoning_tokens", 0)
            sums["cost_usd"] += float(ev.get("cost_usd") or 0)

    if require_finished and last_type != "run_end":
        rep.err("last event is not run_end")
    if require_finished:
        _check_totals(rep, manifest, sums)
    if set(agents) != set(manifest.get("models") or {}):
        rep.err(f"agents in events {sorted(agents)} != run.json models {sorted(manifest.get('models') or {})}")
    for aid, a in agents.items():
        ph = (manifest.get("prompt_hashes") or {}).get(aid) or {}
        if ph.get("system_sha256") != system_sha256(a["system"]):
            rep.err(f"run.json prompt_hashes.{aid}.system_sha256 does not match the last agent_init")
        if ph.get("tools_sha256") != sha256_hex(a["tools"]):
            rep.err(f"run.json prompt_hashes.{aid}.tools_sha256 does not match the last agent_init")
    return rep
