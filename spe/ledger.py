"""Append-only JSONL cost ledger and the budget guard that every API call goes through.

Ledger: one JSON object per line, one line per API call. Default path is `ledger/ledger.jsonl`
at the repository root, tracked in git so the monthly total survives container replacement
(`.gitattributes` sets `merge=union` so appends from parallel sessions merge); override with
`SPE_LEDGER_PATH`. Appends take an exclusive `flock` and write each line with a single
`os.write` on an `O_APPEND` descriptor, so concurrent processes never interleave lines.

Totals are incremental: a Ledger remembers the byte offset it has read up to and keeps running
totals per calendar month and per run, reading only bytes appended since (by any process).
If the file is replaced or rewritten (git checkout/merge) it re-reads from the start.

Budget: each provider has its own monthly cap on the sum of its ledger costs in the current
calendar month (UTC): `SPE_BUDGET_USD_MONTH` (default 100) for Anthropic,
`SPE_OPENAI_BUDGET_USD_MONTH` (default 50) for OpenAI and `SPE_HF_BUDGET_USD_MONTH` (default 20)
for open-weight models served over an OpenAI-compatible API (provider key `hf`). Ledger lines
without a `provider` field predate the field and count as `anthropic`. An optional per-run cap is passed by the caller. The guard is checked
before each call; parallel processes can still overshoot by the calls already in flight.
The Console workspace spend limit is the authoritative cap; this guard is the second line.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = REPO_ROOT / "ledger" / "ledger.jsonl"
DEFAULT_MONTH_CAP_USD = 100.0

ENV_LEDGER_PATH = "SPE_LEDGER_PATH"
ENV_MONTH_CAP = "SPE_BUDGET_USD_MONTH"
DEFAULT_PROVIDER = "anthropic"  # ledger lines without `provider`

# provider -> (cap environment variable, default monthly cap in USD)
PROVIDER_CAPS: dict[str, tuple[str, float]] = {
    "anthropic": (ENV_MONTH_CAP, DEFAULT_MONTH_CAP_USD),
    "openai": ("SPE_OPENAI_BUDGET_USD_MONTH", 50.0),
    "hf": ("SPE_HF_BUDGET_USD_MONTH", 20.0),
}


class BudgetExceeded(RuntimeError):
    """A call would take spending past a configured cap. No request was sent."""

    def __init__(self, message: str, cap_env: str | None = None):
        super().__init__(message)
        self.cap_env = cap_env


class BudgetConfigError(ValueError):
    """A budget environment variable is set but not a valid non-negative number."""


def ledger_path() -> Path:
    raw = os.environ.get(ENV_LEDGER_PATH, "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_LEDGER_PATH


def utcnow() -> datetime:
    return datetime.now(UTC)


def _month_key(ts: Any) -> str:
    return str(ts or "")[:7]  # "YYYY-MM" from an ISO-8601 UTC timestamp


class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else ledger_path()
        self._lock = threading.Lock()
        self._reset()

    @classmethod
    def shared(cls, path: str | Path | None = None) -> Ledger:
        """One instance per path in this process, so incremental state is reused across calls."""
        p = Path(path) if path else ledger_path()
        key = str(p.resolve())
        with _SHARED_LOCK:
            if key not in _SHARED:
                _SHARED[key] = cls(p)
            return _SHARED[key]

    # -- state -------------------------------------------------------------------------
    def _reset(self) -> None:
        self._offset = 0
        self._inode: int | None = None
        self._by_month: dict[str, float] = {}
        self._by_provider_month: dict[tuple[str, str], float] = {}
        self._by_run: dict[str, float] = {}
        self.bytes_read = 0  # total bytes parsed (lets tests prove reads are incremental)

    def _ingest(self, raw: bytes, base_offset: int) -> int:
        """Add complete lines in `raw` to the totals; return bytes consumed."""
        end = raw.rfind(b"\n")
        if end < 0:
            return 0
        chunk = raw[: end + 1]
        line_no_hint = base_offset
        for line in chunk.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{self.path}: corrupt ledger line near byte {line_no_hint}") from exc
            cost = float(e.get("cost_usd") or 0.0)
            m = _month_key(e.get("ts"))
            self._by_month[m] = self._by_month.get(m, 0.0) + cost
            pm = (str(e.get("provider") or DEFAULT_PROVIDER), m)
            self._by_provider_month[pm] = self._by_provider_month.get(pm, 0.0) + cost
            rid = e.get("run_id")
            if rid is not None:
                self._by_run[rid] = self._by_run.get(rid, 0.0) + cost
        self.bytes_read += len(chunk)
        return len(chunk)

    def refresh(self) -> None:
        """Read bytes appended since the last refresh (by any process)."""
        with self._lock:
            try:
                fh = self.path.open("rb")
            except FileNotFoundError:
                self._reset()
                return
            with fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                try:
                    st = os.fstat(fh.fileno())
                    stale = st.st_ino != self._inode or st.st_size < self._offset
                    if not stale and self._offset > 0:
                        fh.seek(self._offset - 1)
                        stale = fh.read(1) != b"\n"  # rewritten in place
                    if stale:
                        self._reset()
                        self._inode = st.st_ino
                    fh.seek(self._offset)
                    raw = fh.read()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            self._offset += self._ingest(raw, self._offset)

    # -- API ---------------------------------------------------------------------------
    def append(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        record = dict(entry)
        record.setdefault("ts", utcnow().isoformat(timespec="milliseconds"))
        line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode("utf-8")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                written = os.write(fd, line)
                if written != len(line):  # pragma: no cover - would need a full disk
                    raise OSError(f"short write to ledger {self.path}")
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return record

    def entries(self) -> Iterator[dict[str, Any]]:
        """Full scan (for reports; budget checks use the incremental totals)."""
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    yield json.loads(raw)

    def month_total(self, now: datetime | None = None, *, provider: str | None = None) -> float:
        """Sum of cost_usd for entries in the calendar month (UTC) containing `now`.

        With `provider`, only that provider's entries (lines without one count as anthropic).
        """
        self.refresh()
        month = (now or utcnow()).astimezone(UTC).strftime("%Y-%m")
        if provider is None:
            return self._by_month.get(month, 0.0)
        return self._by_provider_month.get((provider, month), 0.0)

    def run_total(self, run_id: str) -> float:
        self.refresh()
        return self._by_run.get(run_id, 0.0)


_SHARED: dict[str, Ledger] = {}
_SHARED_LOCK = threading.Lock()


def _env_cap(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise BudgetConfigError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise BudgetConfigError(f"{name}={raw!r} must be a non-negative number")
    return value


@dataclass
class BudgetGuard:
    """Checks spending caps before a call. Raises BudgetExceeded rather than sending."""

    ledger: Ledger
    month_cap_usd: float
    run_cap_usd: float | None = None
    provider: str = DEFAULT_PROVIDER

    @classmethod
    def from_env(
        cls,
        *,
        run_cap_usd: float | None = None,
        ledger: Ledger | None = None,
        provider: str = DEFAULT_PROVIDER,
    ) -> BudgetGuard:
        if provider not in PROVIDER_CAPS:
            raise BudgetConfigError(f"no budget cap defined for provider {provider!r}")
        env, default = PROVIDER_CAPS[provider]
        month_cap = _env_cap(env, default)
        assert month_cap is not None
        if run_cap_usd is not None and run_cap_usd < 0:
            raise BudgetConfigError("run_cap_usd must be non-negative")
        return cls(
            ledger=ledger or Ledger.shared(),
            month_cap_usd=month_cap,
            run_cap_usd=run_cap_usd,
            provider=provider,
        )

    @property
    def cap_env(self) -> str:
        return PROVIDER_CAPS.get(self.provider, (ENV_MONTH_CAP, 0.0))[0]

    def check(self, *, run_id: str | None = None, estimate_usd: float = 0.0) -> None:
        """Raise BudgetExceeded if spent + estimate would exceed a cap.

        The monthly cap counts only this guard's provider; the run cap counts the whole run.
        """
        spent = self.ledger.month_total(provider=self.provider)
        if spent + estimate_usd > self.month_cap_usd:
            raise BudgetExceeded(
                f"monthly {self.provider} budget: spent ${spent:.4f} this month + up to "
                f"${estimate_usd:.4f} for this call exceeds {self.cap_env}="
                f"${self.month_cap_usd:.2f} (ledger: {self.ledger.path})",
                cap_env=self.cap_env,
            )
        if self.run_cap_usd is not None:
            if run_id is None:
                raise BudgetExceeded("a per-run cap is set but the call has no run_id")
            run_spent = self.ledger.run_total(run_id)
            if run_spent + estimate_usd > self.run_cap_usd:
                raise BudgetExceeded(
                    f"run budget: run {run_id!r} spent ${run_spent:.4f} + up to ${estimate_usd:.4f} "
                    f"for this call exceeds the run cap ${self.run_cap_usd:.2f}"
                )
