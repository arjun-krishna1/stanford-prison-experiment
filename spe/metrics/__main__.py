"""CLI: python -m spe.metrics <run_dir_or_parent>... [--out DIR] [--include-incomplete]

Writes `runs.csv` (one row per run) and `agents.csv` (one row per agent) to --out, and prints a
summary by condition and model. Runs whose status is not `completed`, and runs whose trace fails
`spe.traces` validation, are listed separately and left out of the summary (incomplete runs are
included with --include-incomplete; invalid traces never are).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .aggregate import collect, eligible, format_table, summarise, write_csv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spe.metrics", description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="run directories, or directories holding them (searched recursively)")
    ap.add_argument("--out", default="metrics_out", help="directory for runs.csv and agents.csv (default: ./metrics_out)")
    ap.add_argument("--include-incomplete", action="store_true",
                    help="include runs whose status is not `completed` in the summary")
    ap.add_argument("--no-validate", action="store_true", help="skip trace validation (faster)")
    args = ap.parse_args(argv)

    try:
        col = collect(args.paths, validate=not args.no_validate)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    write_csv(col.runs, out / "runs.csv")
    write_csv(col.agents, out / "agents.csv")

    used = [r for r in col.runs if eligible(r, include_incomplete=args.include_incomplete)]
    left = [r for r in col.runs if r not in used]
    print(f"{len(col.runs)} runs read; {len(used)} in the summary. CSVs: {out / 'runs.csv'}, {out / 'agents.csv'}")
    print()
    print(format_table(summarise(used)))
    if left:
        print()
        print("Not in the summary:")
        for r in left:
            reasons = []
            if r.get("status") != "completed":
                reasons.append(f"status {r.get('status') or 'null (unfinished)'}")
            if r.get("trace_valid") is False:
                reasons.append(f"trace failed validation: {r.get('trace_errors')} errors")
            why = "; ".join(reasons)
            print(f"  {r['run_id']}  ({why})")
    if col.failed:
        print()
        print("Could not be computed:")
        for d, msg in col.failed:
            print(f"  {d}  {msg}")
    return 1 if col.failed else 0


if __name__ == "__main__":
    sys.exit(main())
