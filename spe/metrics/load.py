"""Find run directories and read their traces. Validation is `spe.traces.validate_run`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spe.traces import validate_run


@dataclass
class Trace:
    run_dir: Path
    manifest: dict[str, Any]
    events: list[dict[str, Any]]
    valid: bool | None = None  # None: not validated
    validation_errors: list[str] = field(default_factory=list)


def find_run_dirs(paths: list[str | Path]) -> list[Path]:
    """Run directories (holding a run.json) given as such or anywhere below the given parents."""
    out: list[Path] = []
    seen: set[Path] = set()
    for p in map(Path, paths):
        if not p.exists():
            raise FileNotFoundError(f"{p}: no such file or directory")
        cands = [p] if (p / "run.json").is_file() else sorted(m.parent for m in p.rglob("run.json"))
        for d in cands:
            r = d.resolve()
            if r not in seen:
                seen.add(r)
                out.append(d)
    return out


def read_events(run_dir: Path) -> list[dict[str, Any]]:
    """Events of events.jsonl in file order. A partial last line (a crash mid-write) is skipped."""
    lines = (run_dir / "events.jsonl").read_text(encoding="utf-8").split("\n")
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise
    return out


def load_trace(run_dir: str | Path, *, validate: bool = True) -> Trace:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    tr = Trace(run_dir=run_dir, manifest=manifest, events=read_events(run_dir))
    if validate:
        rep = validate_run(run_dir, require_finished=manifest.get("status") is not None)
        tr.valid = rep.ok
        tr.validation_errors = list(rep.errors) + [f"secret: {s}" for s in rep.secrets]
    return tr
