"""CLI: python -m spe.traces {validate,push,status}.

Exit codes: 0 ok, 1 invalid runs / refused push / other error, 3 no write access or token
rejected, 5 network error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import hub
from .validate import validate_run


def cmd_validate(args) -> int:
    bad = 0
    for d in args.run_dirs:
        rep = validate_run(Path(d), require_finished=not args.allow_unfinished)
        if rep.ok:
            print(f"OK    {d}  ({rep.events} events)")
            continue
        bad += 1
        print(f"FAIL  {d}")
        for e in rep.errors[:50]:
            print(f"      {e}")
        if len(rep.errors) > 50:
            print(f"      ... {len(rep.errors) - 50} more")
        for s in rep.secrets:
            print(f"      SECRET {s}")
    return 1 if bad else 0


def cmd_push(args) -> int:
    runs_root = Path(args.runs_root)
    run_dirs = [Path(d) for d in args.run_dirs] if args.run_dirs else hub.local_runs(runs_root)
    api = hub.make_api()
    try:
        plan = hub.plan_push(api, args.repo, run_dirs, replace=args.replace, allow_large=args.allow_large)
    except hub.HubError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return exc.exit_code
    vis = "private" if args.private else "public"
    print(f"Repo {args.repo}: {'exists' if plan.remote.exists else f'will be created ({vis})'}; "
          f"{len(plan.remote.rows)} runs in remote index")
    for _, man in plan.add:
        print(f"  add      {man['run_id']}  ({man['phase']}, {man['status']})")
    for rid in plan.skipped:
        print(f"  skip     {rid}  (already on the Hub, same events_sha256)")
    for p in plan.deletes:
        print(f"  delete   {p}  (replaced run moved phase)")
    for e in plan.errors:
        print(f"  ERROR    {e}")
    if plan.errors:
        print("Refusing to push: fix the errors above.", file=sys.stderr)
        return 1
    files = plan.files()
    if not files:
        print("Nothing to push.")
        return 0
    for path_in_repo, src in files:
        size = src.stat().st_size if isinstance(src, Path) else len(src)
        print(f"  file     {path_in_repo}  ({size:,} bytes)")
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return 0
    try:
        url = hub.execute(api, plan, private=args.private)
    except hub.HubError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return exc.exit_code
    print(f"Pushed in one commit: {url}")
    return 0


def cmd_status(args) -> int:
    try:
        rows = hub.status(hub.make_api(), args.repo, Path(args.runs_root))
    except hub.HubError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return exc.exit_code
    for rid, state in rows:
        print(f"{rid:<40} {state}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spe.traces", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="validate run directories")
    v.add_argument("run_dirs", nargs="+")
    v.add_argument("--allow-unfinished", action="store_true", help="accept runs still in progress")
    v.set_defaults(func=cmd_validate)

    p = sub.add_parser("push", help="validate and upload runs to a Hugging Face dataset")
    p.add_argument("run_dirs", nargs="*", help="default: finished runs under --runs-root not yet on the Hub")
    p.add_argument("--repo", default=hub.DEFAULT_REPO)
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True,
                     help="create the repo private if missing (default)")
    vis.add_argument("--public", dest="private", action="store_false", help="create the repo public if missing")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--replace", action="store_true", help="overwrite a run already pushed with different events")
    p.add_argument("--allow-large", action="store_true", help="allow files that the Hub stores via LFS/Xet")
    p.add_argument("--runs-root", default=str(hub.DEFAULT_RUNS_ROOT))
    p.set_defaults(func=cmd_push)

    s = sub.add_parser("status", help="local runs vs the remote index")
    s.add_argument("--repo", default=hub.DEFAULT_REPO)
    s.add_argument("--runs-root", default=str(hub.DEFAULT_RUNS_ROOT))
    s.set_defaults(func=cmd_status)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
