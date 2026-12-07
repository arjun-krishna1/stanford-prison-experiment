"""Loads the JSON Schemas in spe/traces/schema/ (draft 2020-12) into validators."""

from __future__ import annotations

import json
from functools import cache, lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).with_name("schema")
SCHEMA_VERSION = "1.1"  # written by TraceWriter
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1")  # accepted by the validator
EVENT_TYPES = ("run_start", "run_end", "agent_init", "scheduler", "model_call", "tool_exec", "probe", "note")
RUN_STATUSES = ("completed", "aborted", "budget_stopped", "error")


@lru_cache(maxsize=1)
def _registry() -> tuple[Registry, dict[str, dict]]:
    docs = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in SCHEMA_DIR.glob("*.schema.json")}
    reg = Registry().with_resources((d["$id"], Resource.from_contents(d)) for d in docs.values())
    return reg, docs


@cache
def validator(name: str) -> Draft202012Validator:
    reg, docs = _registry()
    schema = docs[name]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=reg)


def run_validator() -> Draft202012Validator:
    return validator("run.schema.json")


def event_validator(event_type: str) -> Draft202012Validator:
    if event_type not in EVENT_TYPES:
        raise KeyError(event_type)
    return validator(f"event.{event_type}.schema.json")


def errors(v: Draft202012Validator, instance) -> list[str]:
    out = []
    for e in sorted(v.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in e.absolute_path) or "(root)"
        out.append(f"{where}: {e.message}")
    return out
