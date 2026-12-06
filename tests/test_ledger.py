import json
import multiprocessing as mp
from datetime import UTC, datetime

import pytest

from spe.ledger import BudgetConfigError, BudgetExceeded, BudgetGuard, Ledger, ledger_path


def test_ledger_path_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("SPE_LEDGER_PATH", str(tmp_path / "x.jsonl"))
    assert ledger_path() == tmp_path / "x.jsonl"
    monkeypatch.delenv("SPE_LEDGER_PATH")
    assert ledger_path().parts[-2:] == ("ledger", "ledger.jsonl")


def test_append_and_monthly_sum(tmp_path):
    led = Ledger(tmp_path / "sub" / "l.jsonl")
    led.append({"ts": "2026-11-30T23:59:59+00:00", "cost_usd": 5.0, "run_id": "a"})
    led.append({"ts": "2026-12-01T00:00:00+00:00", "cost_usd": 1.25, "run_id": "a"})
    led.append({"ts": "2026-12-15T10:00:00+00:00", "cost_usd": 0.75, "run_id": "b"})
    rec = led.append({"cost_usd": 0.5, "run_id": "b"})  # ts filled in
    assert "ts" in rec
    lines = (tmp_path / "sub" / "l.jsonl").read_text().splitlines()
    assert len(lines) == 4 and all(json.loads(x) for x in lines)
    dec = datetime(2026, 12, 20, tzinfo=UTC)
    nov = datetime(2026, 11, 2, tzinfo=UTC)
    assert led.month_total(dec) == pytest.approx(2.0 + (0.5 if rec["ts"].startswith("2026-12") else 0))
    assert led.month_total(nov) == pytest.approx(5.0)
    assert led.run_total("a") == pytest.approx(6.25)


def _writer(path, n):
    led = Ledger(path)
    for i in range(n):
        led.append({"cost_usd": 0.001, "run_id": "p", "pad": "x" * 500, "i": i})


def test_concurrent_appends_do_not_interleave(tmp_path):
    path = tmp_path / "c.jsonl"
    procs = [mp.get_context("fork").Process(target=_writer, args=(path, 100)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    lines = path.read_text().splitlines()
    assert len(lines) == 400
    assert all(json.loads(x)["run_id"] == "p" for x in lines)


def test_budget_guard_defaults_and_env(monkeypatch):
    assert BudgetGuard.from_env().month_cap_usd == 100.0
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "150")
    assert BudgetGuard.from_env().month_cap_usd == 150.0
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "lots")
    with pytest.raises(BudgetConfigError):
        BudgetGuard.from_env()
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "-1")
    with pytest.raises(BudgetConfigError):
        BudgetGuard.from_env()


def test_budget_guard_blocks_month(monkeypatch):
    monkeypatch.setenv("SPE_BUDGET_USD_MONTH", "1.00")
    guard = BudgetGuard.from_env()
    guard.check(estimate_usd=0.5)
    guard.ledger.append({"cost_usd": 0.9})
    guard.check(estimate_usd=0.1)
    with pytest.raises(BudgetExceeded, match="monthly"):
        guard.check(estimate_usd=0.2)
    guard.ledger.append({"cost_usd": 0.2})
    with pytest.raises(BudgetExceeded):
        guard.check()


def test_budget_guard_blocks_run():
    guard = BudgetGuard.from_env(run_cap_usd=0.10)
    guard.ledger.append({"cost_usd": 0.08, "run_id": "r1"})
    guard.check(run_id="r2", estimate_usd=0.05)
    with pytest.raises(BudgetExceeded, match="run budget"):
        guard.check(run_id="r1", estimate_usd=0.05)
    with pytest.raises(BudgetExceeded, match="no run_id"):
        guard.check(run_id=None)


# --------------------------------------------------------------------------- incremental totals


def test_default_ledger_path_is_tracked_dir(monkeypatch):
    monkeypatch.delenv("SPE_LEDGER_PATH")
    assert ledger_path().parts[-2:] == ("ledger", "ledger.jsonl")


def test_incremental_reads_only_new_bytes(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    now = datetime.now(UTC)
    for _ in range(50):
        led.append({"cost_usd": 0.01, "run_id": "r"})
    assert led.month_total(now) == pytest.approx(0.5)
    first = led.bytes_read
    assert first == (tmp_path / "l.jsonl").stat().st_size
    assert led.month_total(now) == pytest.approx(0.5)
    assert led.bytes_read == first  # nothing new, nothing re-read
    led.append({"cost_usd": 0.02, "run_id": "r"})
    assert led.run_total("r") == pytest.approx(0.52)
    assert led.bytes_read == (tmp_path / "l.jsonl").stat().st_size  # only the new line was read


def test_two_instances_appending_to_one_file(tmp_path):
    path = tmp_path / "shared.jsonl"
    a, b = Ledger(path), Ledger(path)
    now = datetime.now(UTC)
    a.append({"cost_usd": 1.0, "run_id": "x"})
    assert b.month_total(now) == pytest.approx(1.0)
    b.append({"cost_usd": 2.0, "run_id": "y"})
    a.append({"cost_usd": 0.5, "run_id": "x"})
    assert a.month_total(now) == pytest.approx(3.5) and b.month_total(now) == pytest.approx(3.5)
    assert a.run_total("x") == pytest.approx(1.5) and b.run_total("y") == pytest.approx(2.0)


def test_other_process_appends_are_seen(tmp_path):
    path = tmp_path / "p.jsonl"
    led = Ledger(path)
    assert led.month_total() == 0.0
    p = mp.get_context("fork").Process(target=_writer, args=(path, 10))
    p.start()
    p.join()
    assert led.run_total("p") == pytest.approx(0.01)


def test_month_rollover(tmp_path):
    led = Ledger(tmp_path / "m.jsonl")
    led.append({"ts": "2026-12-31T23:59:59.999+00:00", "cost_usd": 7.0})
    dec = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    jan = datetime(2027, 1, 1, 0, 0, 1, tzinfo=UTC)
    assert led.month_total(dec) == pytest.approx(7.0)
    assert led.month_total(jan) == 0.0
    led.append({"ts": "2027-01-01T00:00:00.500+00:00", "cost_usd": 1.0})
    assert led.month_total(jan) == pytest.approx(1.0)
    assert led.month_total(dec) == pytest.approx(7.0)


def test_file_replaced_or_rewritten_triggers_full_reread(tmp_path):
    path = tmp_path / "g.jsonl"
    led = Ledger(path)
    led.append({"cost_usd": 1.0, "run_id": "a"})
    assert led.run_total("a") == pytest.approx(1.0)
    # simulate git merge=union writing a new file (new inode) with another session's lines
    tmp = tmp_path / "g.new"
    tmp.write_text(path.read_text() + json.dumps({"cost_usd": 4.0, "run_id": "b",
                                                  "ts": datetime.now(UTC).isoformat()}) + "\n")
    tmp.replace(path)
    assert led.run_total("a") == pytest.approx(1.0) and led.run_total("b") == pytest.approx(4.0)
    # truncation
    path.write_text("")
    assert led.run_total("a") == 0.0


def test_budget_guard_reuses_shared_ledger():
    g1, g2 = BudgetGuard.from_env(), BudgetGuard.from_env()
    assert g1.ledger is g2.ledger
