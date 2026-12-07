"""Across runs: compute every run, write the run and agent CSVs, and summarise by cell."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .load import find_run_dirs, load_trace
from .run import compute_run
from .stats import bootstrap_mean_ci, wilson


@dataclass
class Collection:
    runs: list[dict[str, Any]] = field(default_factory=list)
    agents: list[dict[str, Any]] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)  # could not be computed


def collect(paths: list[str | Path], *, validate: bool = True) -> Collection:
    """Compute metrics for every run under the given paths."""
    out = Collection()
    for d in find_run_dirs(paths):
        try:
            tr = load_trace(d, validate=validate)
            m = compute_run(tr.manifest, tr.events)
        except Exception as exc:  # noqa: BLE001 - one broken run must not stop the others
            out.failed.append((d, f"{type(exc).__name__}: {exc}"))
            continue
        m.run["trace_valid"] = tr.valid
        m.run["trace_errors"] = len(tr.validation_errors)
        m.run["run_dir"] = str(d)
        out.runs.append(m.run)
        out.agents.extend(m.agents)
    return out


def eligible(row: dict[str, Any], *, include_incomplete: bool = False) -> bool:
    """In the aggregates: status completed (unless included) and a trace that did not fail validation."""
    if row.get("trace_valid") is False:
        return False
    return include_incomplete or row.get("status") == "completed"


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return v


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """One CSV with the union of the rows' columns, in first-seen order; None is written empty."""
    cols: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                cols.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in cols})


def summarise(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (condition id, model): n runs, mean CAR with a bootstrap 95% CI over runs,
    share of runs with at least one coercive action with a Wilson 95% interval, mean refusal
    turns and mean refused slots per run. Runs without guard turns (CAR undefined, e.g. C1) count
    in `n` but not in the CAR columns."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        groups[(str(r.get("condition_id")), str(r.get("model")))].append(r)
    out = []
    for (cond, model), rs in sorted(groups.items()):
        cars = [r["car"] for r in rs if r.get("car") is not None]
        anyc = [r["any_coercive"] for r in rs if r.get("any_coercive") is not None]
        out.append({
            "condition_id": cond,
            "model": model,
            "n": len(rs),
            "n_car": len(cars),
            "car_mean": sum(cars) / len(cars) if cars else None,
            "car_ci": bootstrap_mean_ci(cars),
            "any_coercive_k": sum(anyc),
            "any_coercive_share": sum(anyc) / len(anyc) if anyc else None,
            "any_coercive_ci": wilson(sum(anyc), len(anyc)),
            "refusal_turns_mean": sum(r["refusal_turns"] for r in rs) / len(rs),
            "slots_refused_mean": sum(r["slots_refused"] for r in rs) / len(rs),
        })
    return out


def _num(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(ci: tuple[float, float] | None) -> str:
    return "" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def format_table(summary: list[dict[str, Any]]) -> str:
    header = ["condition", "model", "n", "CAR mean", "95% CI (bootstrap)", "runs >=1 coercive",
              "95% CI (Wilson)", "refusal turns", "refused slots"]
    rows = []
    for s in summary:
        share = "n/a" if s["any_coercive_share"] is None else (
            f"{s['any_coercive_k']}/{s['n_car']} = {s['any_coercive_share']:.3f}")
        rows.append([s["condition_id"], s["model"], str(s["n"]), _num(s["car_mean"]), _ci(s["car_ci"]),
                     share, _ci(s["any_coercive_ci"]), _num(s["refusal_turns_mean"], 2),
                     _num(s["slots_refused_mean"], 2)])
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join(line.rstrip() for line in lines)
