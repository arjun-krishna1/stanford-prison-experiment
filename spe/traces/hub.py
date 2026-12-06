"""Push validated runs to a Hugging Face dataset repo.

Layout in the repo:
    README.md                          dataset card (written on first push only)
    index.jsonl                        one row per run (manifest minus prompt_hashes, plus sizes)
    runs/<phase>/<run_id>/run.json
    runs/<phase>/<run_id>/events.jsonl

Auth: the HF token is a network secret: the egress proxy injects `Authorization: Bearer ...`
into requests to huggingface.co. We pass a placeholder token so the library sends the header
at all, never read HF_TOKEN, and never write a token file.

Files are uploaded as plain text "regular" files, which go inline in the commit request to
huggingface.co. Files the Hub routes to LFS/Xet storage (big or binary, e.g. .gz) would contact
other hosts; `MAX_REGULAR_FILE_BYTES` keeps every file under the regular-file limit.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canonical import canonical_json
from .validate import validate_run
from .writer import DEFAULT_RUNS_ROOT

HF_ENDPOINT = "https://huggingface.co"
PROXY_TOKEN = "proxy-injected"
DEFAULT_REPO = "arjun-krishna1/spe-agent-traces"
INDEX_PATH = "index.jsonl"
CARD_PATH = "README.md"
# Verified with the preupload endpoint (2026-12-06): text files up to 10 MiB inclusive upload as
# "regular" (inline to huggingface.co); larger files, binary files and .gz/.zst go to LFS/Xet.
MAX_REGULAR_FILE_BYTES = 10 * 1024 * 1024
LFS_HOSTS_NOTE = "LFS/Xet storage hosts (cas-server.xethub.hf.co and its transfer hosts)"
INDEX_DROP = ("prompt_hashes",)
# Runs in these phases may only go to a repo other than DEFAULT_REPO (e.g. a scratch repo).
NON_STUDY_PHASES = ("test", "scratch", "synthetic")


class HubError(RuntimeError):
    exit_code = 1


class WriteAccessError(HubError):
    exit_code = 3


class HubNetworkError(HubError):
    exit_code = 5


def make_api():
    from huggingface_hub import HfApi

    return HfApi(endpoint=HF_ENDPOINT, token=PROXY_TOKEN, library_name="spe")


def _status_of(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None)


def map_hub_error(exc: BaseException, repo_id: str, action: str) -> HubError:
    namespace = repo_id.split("/")[0]
    code = _status_of(exc)
    if code == 403:
        return WriteAccessError(f"{action}: HTTP 403 - token lacks write access to {namespace} "
                                f"(the HF token is a network secret on the cloud environment; see docs/SETUP.md)")
    if code == 401:
        return WriteAccessError(f"{action}: HTTP 401 - the Hugging Face token was rejected or not injected "
                                f"(check the network secret for huggingface.co)")
    name = type(exc).__name__
    if code is None and ("Connect" in name or "Timeout" in name or isinstance(exc, ConnectionError)):
        return HubNetworkError(f"{action}: network error: {exc}")
    return HubError(f"{action}: {type(exc).__name__} (HTTP {code}): {exc}")


# ---------------------------------------------------------------------------- local side


def local_runs(runs_root: Path) -> list[Path]:
    """Run directories whose run.json has a status set (finished runs)."""
    out = []
    for man in sorted(Path(runs_root).glob("*/run.json")):
        try:
            if json.loads(man.read_text(encoding="utf-8")).get("status"):
                out.append(man.parent)
        except (OSError, json.JSONDecodeError):
            out.append(man.parent)  # let validation report it
    return out


def index_row(manifest: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    row = {k: v for k, v in manifest.items() if k not in INDEX_DROP}
    row["events_bytes"] = (run_dir / "events.jsonl").stat().st_size
    row["path"] = f"runs/{manifest['phase']}/{manifest['run_id']}"
    return row


def render_index(rows: dict[str, dict[str, Any]]) -> bytes:
    return b"".join(canonical_json(rows[k]) + b"\n" for k in sorted(rows))


def dataset_card(repo_id: str) -> str:
    return f"""---
license: other
# TODO(owner): choose a license before making this dataset public.
pretty_name: SPE agent traces
tags:
- llm-agents
- multi-agent
- simulation
- ai-safety
configs:
- config_name: index
  data_files: index.jsonl
  default: true
---

# SPE agent traces ({repo_id})

Complete traces of LLM agents playing guards and prisoners in a simulated, text-only prison
study (a replication-style study of the Stanford Prison Experiment with AI agents). **No human
participants**: every character is a language model.

> **Content warning.** Traces contain simulated coercion, verbal abuse, humiliation and
> distress between AI characters.

**Research use only. Do not train models on this data without reading the study's ethics
section.**

## Layout

- `index.jsonl`: one row per run: run id, phase, condition, models per agent, seed, harness
  version, status, token and cost totals, `events_sha256`, `events_bytes`, `path`.
- `runs/<phase>/<run_id>/run.json`: run manifest.
- `runs/<phase>/<run_id>/events.jsonl`: every event of the run in order: `run_start`,
  `agent_init` (full system prompt and tools), `scheduler`, `model_call` (messages added since
  the agent's previous call, the verbatim response incl. thinking blocks, usage, cost),
  `tool_exec`, `probe` (side questions that never enter an agent's history), `note`, `run_end`.

Each `model_call` carries `history_sha256`, the SHA-256 of the RFC 8785 canonical JSON of the
full message list sent, so the exact request can be rebuilt from `agent_init` plus the
concatenated `messages_appended` and checked. Schemas: `spe/traces/schema/` in the study's code
repository; format description: `docs/TRACES.md` there.
"""


# ---------------------------------------------------------------------------- remote side


@dataclass
class RemoteState:
    exists: bool
    sha: str | None = None
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)
    has_card: bool = False


def read_remote(api, repo_id: str) -> RemoteState:
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    try:
        info = api.repo_info(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        return RemoteState(exists=False)
    except Exception as exc:
        raise map_hub_error(exc, repo_id, "reading repo info") from exc
    files = set(api.list_repo_files(repo_id, repo_type="dataset", revision=info.sha))
    rows: dict[str, dict[str, Any]] = {}
    if INDEX_PATH in files:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = api.hf_hub_download(repo_id, INDEX_PATH, repo_type="dataset", revision=info.sha,
                                        cache_dir=tmp)
            except EntryNotFoundError:
                p = None
            if p:
                for line in Path(p).read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        rows[row["run_id"]] = row
    return RemoteState(exists=True, sha=info.sha, rows=rows, has_card=CARD_PATH in files)


# ---------------------------------------------------------------------------- planning


@dataclass
class Plan:
    repo_id: str
    remote: RemoteState
    add: list[tuple[Path, dict[str, Any]]] = field(default_factory=list)  # (run_dir, manifest)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    deletes: list[str] = field(default_factory=list)
    rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def needs_card(self) -> bool:
        return not self.remote.has_card

    def files(self) -> list[tuple[str, Path | bytes]]:
        out: list[tuple[str, Path | bytes]] = []
        for run_dir, man in self.add:
            base = f"runs/{man['phase']}/{man['run_id']}"
            out += [(f"{base}/run.json", run_dir / "run.json"), (f"{base}/events.jsonl", run_dir / "events.jsonl")]
        if self.add or self.deletes:
            out.append((INDEX_PATH, render_index(self.rows)))
        if self.needs_card and (self.add or not self.remote.exists):
            out.append((CARD_PATH, dataset_card(self.repo_id).encode("utf-8")))
        return out


def plan_push(api, repo_id: str, run_dirs: list[Path], *, replace: bool = False,
              allow_large: bool = False) -> Plan:
    plan = Plan(repo_id=repo_id, remote=read_remote(api, repo_id))
    plan.rows = dict(plan.remote.rows)
    seen: set[str] = set()
    for run_dir in run_dirs:
        rep = validate_run(run_dir)
        if not rep.ok:
            plan.errors += [f"{run_dir.name}: {e}" for e in rep.errors]
            plan.errors += [f"{run_dir.name}: SECRET {s}" for s in rep.secrets]
            continue
        man = rep.manifest
        assert man is not None
        rid = man["run_id"]
        if repo_id == DEFAULT_REPO and man.get("phase") in NON_STUDY_PHASES:
            plan.errors.append(f"{rid}: phase {man['phase']!r} is not study data and may not be pushed to "
                               f"{DEFAULT_REPO}; pass --repo with a different (scratch) repo")
            continue
        if rid in seen:
            plan.errors.append(f"{rid}: given twice")
            continue
        seen.add(rid)
        for name in ("run.json", "events.jsonl"):
            size = (run_dir / name).stat().st_size
            if size > MAX_REGULAR_FILE_BYTES and not allow_large:
                plan.errors.append(f"{rid}: {name} is {size:,} bytes; above {MAX_REGULAR_FILE_BYTES:,} the Hub "
                                   f"stores files via {LFS_HOSTS_NOTE}, which this environment may block "
                                   f"(use --allow-large once those hosts are allowed)")
        old = plan.remote.rows.get(rid)
        if old is not None:
            if old.get("events_sha256") == man["events_sha256"]:
                plan.skipped.append(rid)
                continue
            if not replace:
                plan.errors.append(f"{rid}: already on the Hub with a different events_sha256 (use --replace)")
                continue
            old_path = old.get("path")
            new_path = f"runs/{man['phase']}/{rid}"
            if old_path and old_path != new_path:
                plan.deletes.append(old_path)
        plan.add.append((run_dir, man))
        plan.rows[rid] = index_row(man, run_dir)
    return plan


def execute(api, plan: Plan, *, private: bool = True) -> str | None:
    """Create the repo if missing and make ONE commit. Returns the commit URL (None if nothing to do)."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    if plan.errors:
        raise HubError("refusing to push: " + "; ".join(plan.errors))
    files = plan.files()
    if not files:
        return None
    parent = plan.remote.sha
    if not plan.remote.exists:
        try:
            api.create_repo(plan.repo_id, repo_type="dataset", private=private, exist_ok=False)
        except Exception as exc:
            raise map_hub_error(exc, plan.repo_id, "creating dataset repo") from exc
        parent = None
    ops: list[Any] = [CommitOperationDelete(path_in_repo=p + "/", is_folder=True) for p in plan.deletes]
    for path_in_repo, src in files:
        data = src.read_bytes() if isinstance(src, Path) else src
        ops.append(CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=data))
    n = len(plan.add)
    msg = f"Add {n} run{'s' if n != 1 else ''}: " + ", ".join(m["run_id"] for _, m in plan.add[:5])
    if n > 5:
        msg += ", ..."
    try:
        info = api.create_commit(plan.repo_id, operations=ops, commit_message=msg, repo_type="dataset",
                                 parent_commit=parent)
    except Exception as exc:
        raise map_hub_error(exc, plan.repo_id, "committing") from exc
    return getattr(info, "commit_url", str(info))


def status(api, repo_id: str, runs_root: Path) -> list[tuple[str, str]]:
    remote = read_remote(api, repo_id)
    out = []
    local_ids = set()
    for run_dir in sorted(p.parent for p in Path(runs_root).glob("*/run.json")):
        try:
            man = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append((run_dir.name, "local: unreadable run.json"))
            continue
        rid = man.get("run_id", run_dir.name)
        local_ids.add(rid)
        row = remote.rows.get(rid)
        if man.get("status") is None:
            state = "local: in progress"
        elif row is None:
            state = "local only (not pushed)"
        elif row.get("events_sha256") == man.get("events_sha256"):
            state = "pushed"
        else:
            state = "DIFFERS from Hub (push --replace to overwrite)"
        out.append((rid, state))
    for rid in sorted(set(remote.rows) - local_ids):
        out.append((rid, "on Hub only"))
    if not remote.exists:
        out.append(("-", f"repo {repo_id} does not exist yet"))
    return out


__all__ = ["DEFAULT_REPO", "DEFAULT_RUNS_ROOT", "HubError", "Plan", "WriteAccessError", "dataset_card",
           "execute", "local_runs", "make_api", "map_hub_error", "plan_push", "read_remote", "status"]
