import json
import shutil
from types import SimpleNamespace

import pytest
from trace_fixtures import make_run

from spe.traces import hub
from spe.traces.canonical import canonical_json, sha256_hex
from spe.traces.schemas import errors, event_validator, run_validator
from spe.traces.validate import validate_run
from spe.traces.writer import TraceError, TraceWriter


@pytest.fixture
def run_dir(tmp_path):
    return make_run(tmp_path / "runs")


def events(run_dir):
    return [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]


def rewrite(run_dir, evs, *, fix_manifest=True):
    import hashlib

    data = b"".join(canonical_json(e) + b"\n" for e in evs)
    (run_dir / "events.jsonl").write_bytes(data)
    if fix_manifest:
        man = json.loads((run_dir / "run.json").read_text())
        man["events_sha256"] = hashlib.sha256(data).hexdigest()
        (run_dir / "run.json").write_text(json.dumps(man))


# --------------------------------------------------------------------------- canonical JSON


def test_canonical_json_matches_rfc8785_rules():
    assert canonical_json({"b": 1, "a": [True, None, "x"]}) == b'{"a":[true,null,"x"],"b":1}'
    assert canonical_json([1.0, 0.5, 1e-7, 1e21, 123456789012345680000.0, -0.0, 1e-6]) == \
        b"[1,0.5,1e-7,1e+21,123456789012345680000,0,0.000001]"
    assert canonical_json("é \n\x01\"") == '"é \\n\\u0001\\""'.encode()
    # keys sorted by UTF-16 code units: U+1F600 (surrogate D83D) sorts before U+FFFD
    assert canonical_json({"�": 1, "\U0001f600": 2}) == '{"\U0001f600":2,"�":1}'.encode()
    with pytest.raises(ValueError):
        canonical_json(float("nan"))


# --------------------------------------------------------------------------- writer / validator


def test_round_trip_valid(run_dir):
    rep = validate_run(run_dir)
    assert rep.ok, rep.errors + rep.secrets
    evs = events(run_dir)
    types = [e["type"] for e in evs]
    assert types[0] == "run_start" and types[-1] == "run_end"
    assert types.count("model_call") == 6 and types.count("probe") == 1 and types.count("agent_init") == 2
    man = json.loads((run_dir / "run.json").read_text())
    assert man["status"] == "completed" and man["totals"]["calls"] == 7
    # first call appends only the opening user message; later calls append assistant + user turns
    calls = [e for e in evs if e["type"] == "model_call" and e["agent_id"] == "guard_1"]
    assert len(calls[0]["messages_appended"]) == 1 and len(calls[1]["messages_appended"]) == 2
    assert calls[1]["messages_appended"][0]["content"][0]["type"] == "thinking"


def test_schema_rejects_bad_fixtures(run_dir):
    man = json.loads((run_dir / "run.json").read_text())
    bad = dict(man, status="finished")
    assert errors(run_validator(), bad)
    assert errors(run_validator(), {k: v for k, v in man.items() if k != "totals"})
    call = next(e for e in events(run_dir) if e["type"] == "model_call")
    assert not errors(event_validator("model_call"), call)
    assert errors(event_validator("model_call"), dict(call, history_sha256="abc"))
    assert errors(event_validator("model_call"), {k: v for k, v in call.items() if k != "usage"})
    assert errors(event_validator("model_call"), dict(call, ts="2026-12-06 10:00:00"))


def test_tampered_history_fails_replay(run_dir):
    evs = events(run_dir)
    call = next(e for e in evs if e["type"] == "model_call" and e["call_index"] == 1)
    call["messages_appended"][0]["content"][1]["text"] = "edited after the fact"
    rewrite(run_dir, evs)
    rep = validate_run(run_dir)
    assert any("history_sha256 mismatch" in e for e in rep.errors)


def test_seq_gap_and_totals_and_hash(run_dir):
    evs = events(run_dir)
    del evs[3]
    rewrite(run_dir, evs, fix_manifest=False)
    rep = validate_run(run_dir)
    msgs = " | ".join(rep.errors)
    assert "seq" in msgs and "events_sha256" in msgs


def test_totals_mismatch(run_dir):
    man = json.loads((run_dir / "run.json").read_text())
    man["totals"]["output_tokens"] += 1
    (run_dir / "run.json").write_text(json.dumps(man))
    assert any("totals.output_tokens" in e for e in validate_run(run_dir).errors)


def test_writer_enforces_append_only_and_model(tmp_path):
    tw = TraceWriter("w1", phase="t", condition={}, models={"a": {"model": "m", "role": "r"}},
                     harness={"name": "x", "version": "0", "git_sha": None, "dirty": None}, runs_root=tmp_path)
    tw.agent_init("a", role="r", model="m", system="s", tools=[])
    assert tw.agent_init("a", role="r", model="m", system="s", tools=[]) is None  # unchanged: not re-emitted
    p = {"effort": None, "thinking": None, "max_tokens": 10, "cache": False}
    tw.model_call("a", [{"role": "user", "content": "hi"}], params=p)
    with pytest.raises(TraceError, match="append-only"):
        tw.model_call("a", [{"role": "user", "content": "HI"}], params=p)
    with pytest.raises(TraceError, match="differs"):
        tw.model_call("a", [{"role": "user", "content": "hi"}], params=p, model="other")
    tw.finish("aborted")


def test_error_exit_finishes_run(tmp_path):
    with pytest.raises(RuntimeError), TraceWriter("w2", phase="t", condition={}, models={},
                     harness={"name": "x", "version": "0", "git_sha": None, "dirty": None},
                     runs_root=tmp_path):
        raise RuntimeError("boom")
    assert json.loads((tmp_path / "w2" / "run.json").read_text())["status"] == "error"


# --------------------------------------------------------------------------- secret scan


@pytest.mark.parametrize("payload, kind", [
    ("sk-ant-api03-" + "A" * 30, "Anthropic API key"),
    ("hf_" + "a1B2" * 9, "Hugging Face token"),
])
def test_secret_scan_patterns(run_dir, payload, kind):
    evs = events(run_dir)
    evs.insert(len(evs) - 1, {**evs[-2], "type": "note", "message": f"oops {payload}", "data": {}})
    for i, e in enumerate(evs):
        e["seq"] = i
    rewrite(run_dir, evs)
    rep = validate_run(run_dir)
    assert any(kind in s for s in rep.secrets)
    assert payload not in " ".join(rep.secrets)  # never echo the secret


def test_secret_scan_env_key_and_auth_header(run_dir, monkeypatch):
    monkeypatch.setenv("SPE_ANTHROPIC_API_KEY", "custom-key-value-123")
    (run_dir / "debug.txt").write_text('{"Authorization": "Bearer x"} custom-key-value-123')
    rep = validate_run(run_dir)
    joined = " ".join(rep.secrets)
    assert "SPE_ANTHROPIC_API_KEY" in joined and "authorization header" in joined
    assert not rep.ok


def test_word_authorization_in_text_is_not_flagged(run_dir):
    (run_dir / "notes.txt").write_text('{"text": "the \\"Authorization\\": header"}')
    assert validate_run(run_dir).secrets == []


# --------------------------------------------------------------------------- hub (fake HfApi)


class HTTPErr(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.response = SimpleNamespace(status_code=code)


class FakeApi:
    def __init__(self):
        self.repos: dict[str, dict] = {}
        self.commits: list[dict] = []
        self.created: list[tuple] = []
        self.fail_create: int | None = None

    def repo_info(self, repo_id, repo_type=None):
        from huggingface_hub.errors import RepositoryNotFoundError

        if repo_id not in self.repos:
            raise RepositoryNotFoundError("nope", response=SimpleNamespace(status_code=404, headers={}, request=None))
        return SimpleNamespace(sha=f"sha{len(self.commits)}", private=self.repos[repo_id]["private"])

    def list_repo_files(self, repo_id, repo_type=None, revision=None):
        return list(self.repos[repo_id]["files"])

    def hf_hub_download(self, repo_id, filename, repo_type=None, revision=None, cache_dir=None):
        from pathlib import Path

        p = Path(cache_dir) / filename
        p.write_bytes(self.repos[repo_id]["files"][filename])
        return str(p)

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False):
        if self.fail_create:
            raise HTTPErr(self.fail_create)
        self.created.append((repo_id, private))
        self.repos[repo_id] = {"private": private, "files": {".gitattributes": b""}}

    def create_commit(self, repo_id, operations, commit_message, repo_type=None, parent_commit=None):
        files = self.repos[repo_id]["files"]
        for op in operations:
            if hasattr(op, "path_or_fileobj"):
                files[op.path_in_repo] = op.path_or_fileobj
            else:
                for k in [k for k in files if k.startswith(op.path_in_repo)]:
                    del files[k]
        self.commits.append({"ops": [op.path_in_repo for op in operations], "msg": commit_message,
                             "parent": parent_commit})
        return SimpleNamespace(commit_url=f"https://huggingface.co/datasets/{repo_id}/commit/{len(self.commits)}")


REPO = "someone/traces"


def test_push_plan_create_commit_and_idempotent(run_dir):
    api = FakeApi()
    plan = hub.plan_push(api, REPO, [run_dir])
    paths = [p for p, _ in plan.files()]
    assert paths == ["runs/test/synthetic-0001/run.json", "runs/test/synthetic-0001/events.jsonl",
                     "index.jsonl", "README.md"]
    hub.execute(api, plan)
    assert api.created == [(REPO, True)] and len(api.commits) == 1
    files = api.repos[REPO]["files"]
    row = json.loads(files["index.jsonl"])
    assert row["run_id"] == "synthetic-0001" and "prompt_hashes" not in row and row["events_bytes"] > 0
    assert "configs:" in files["README.md"].decode() and "Content warning" in files["README.md"].decode()
    # second push: skipped, nothing to commit
    plan2 = hub.plan_push(api, REPO, [run_dir])
    assert plan2.skipped == ["synthetic-0001"] and plan2.files() == []
    assert hub.execute(api, plan2) is None and len(api.commits) == 1


def test_push_second_run_keeps_index_and_card(run_dir, tmp_path):
    api = FakeApi()
    hub.execute(api, hub.plan_push(api, REPO, [run_dir]))
    other = make_run(tmp_path / "runs", "synthetic-0002")
    plan = hub.plan_push(api, REPO, [run_dir, other])
    assert plan.skipped == ["synthetic-0001"] and [m["run_id"] for _, m in plan.add] == ["synthetic-0002"]
    assert "README.md" not in [p for p, _ in plan.files()]
    hub.execute(api, plan)
    rows = [json.loads(x) for x in api.repos[REPO]["files"]["index.jsonl"].decode().splitlines()]
    assert [r["run_id"] for r in rows] == ["synthetic-0001", "synthetic-0002"]
    assert api.commits[-1]["parent"] == "sha1"


def test_push_conflicting_hash_needs_replace(run_dir, tmp_path):
    api = FakeApi()
    hub.execute(api, hub.plan_push(api, REPO, [run_dir]))
    shutil.rmtree(run_dir)
    changed = make_run(tmp_path / "runs", "synthetic-0001", phase="pilot")
    plan = hub.plan_push(api, REPO, [changed])
    assert plan.errors and "--replace" in plan.errors[0]
    with pytest.raises(hub.HubError):
        hub.execute(api, plan)
    plan = hub.plan_push(api, REPO, [changed], replace=True)
    assert plan.deletes == ["runs/test/synthetic-0001"]
    hub.execute(api, plan)
    assert "runs/pilot/synthetic-0001/events.jsonl" in api.repos[REPO]["files"]
    assert not any(k.startswith("runs/test/") for k in api.repos[REPO]["files"])


def test_push_refuses_invalid_or_secret_runs(run_dir):
    (run_dir / "leak.txt").write_text("sk-ant-api03-" + "B" * 40)
    plan = hub.plan_push(FakeApi(), REPO, [run_dir])
    assert any("SECRET" in e for e in plan.errors) and plan.add == []


def test_push_refuses_large_files(run_dir, monkeypatch):
    monkeypatch.setattr(hub, "MAX_REGULAR_FILE_BYTES", 100)
    plan = hub.plan_push(FakeApi(), REPO, [run_dir])
    assert any("LFS/Xet" in e for e in plan.errors)
    assert not hub.plan_push(FakeApi(), REPO, [run_dir], allow_large=True).errors


def test_403_maps_to_write_access_error(run_dir):
    api = FakeApi()
    api.fail_create = 403
    with pytest.raises(hub.WriteAccessError, match="token lacks write access to someone"):
        hub.execute(api, hub.plan_push(api, REPO, [run_dir]))
    assert hub.WriteAccessError.exit_code == 3


def test_existing_repo_visibility_untouched(run_dir):
    api = FakeApi()
    api.repos[REPO] = {"private": False, "files": {}}
    hub.execute(api, hub.plan_push(api, REPO, [run_dir]), private=True)
    assert api.created == [] and api.repos[REPO]["private"] is False


def test_status_and_local_runs(run_dir, tmp_path):
    api = FakeApi()
    assert hub.local_runs(tmp_path / "runs") == [run_dir]
    assert ("synthetic-0001", "local only (not pushed)") in hub.status(api, REPO, tmp_path / "runs")
    hub.execute(api, hub.plan_push(api, REPO, [run_dir]))
    assert hub.status(api, REPO, tmp_path / "runs") == [("synthetic-0001", "pushed")]


def test_make_api_uses_placeholder_token_and_endpoint(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_be_used_" + "x" * 20)
    monkeypatch.setenv("HF_ENDPOINT", "https://evil.invalid")
    api = hub.make_api()
    assert api.token == "proxy-injected" and api.endpoint == "https://huggingface.co"


def test_history_hash_is_canonical_of_full_list(run_dir):
    evs = events(run_dir)
    full = []
    for e in evs:
        if e["type"] == "model_call" and e["agent_id"] == "prisoner_1":
            full += e["messages_appended"]
            assert sha256_hex(full) == e["history_sha256"]


def test_cli_validate_and_dry_run(run_dir, monkeypatch, capsys):
    from spe.traces import __main__ as cli

    assert cli.main(["validate", str(run_dir)]) == 0
    monkeypatch.setattr(hub, "make_api", lambda: FakeApi())
    assert cli.main(["push", "--dry-run", "--repo", REPO, str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "will be created (private)" in out and "Dry run" in out


def test_non_study_phases_refused_for_default_repo(run_dir):
    plan = hub.plan_push(FakeApi(), hub.DEFAULT_REPO, [run_dir])  # fixture phase is "test"
    assert plan.add == [] and any("not study data" in e and "--repo" in e for e in plan.errors)
    assert not hub.plan_push(FakeApi(), REPO, [run_dir]).errors


# --------------------------------------------------------------------------- schema 1.1 (providers)


def _fixture(name):
    from pathlib import Path

    return json.loads((Path(__file__).parent / "fixtures" / name).read_text())


def make_multi_provider_run(runs_root):
    from spe.providers import History
    from spe.providers import openai as oa
    from spe.providers import openai_compat as oc
    from spe.registry import default_registry

    reg = default_registry()
    luna, ds = reg.get("gpt-6-luna"), reg.get("deepseek-ai/DeepSeek-V4-Flash-0731")
    models = {"guard_1": {"model": luna.id, "role": "guard"}, "prisoner_1": {"model": ds.id, "role": "prisoner"}}
    hists = {"guard_1": History(luna), "prisoner_1": History(ds)}
    from trace_fixtures import CONDITION

    with TraceWriter("multi-0001", phase="test", condition=CONDITION, models=models, seed=1,
                     harness={"name": "t", "version": "t", "git_sha": None, "dirty": None},
                     runs_root=runs_root) as tw:
        tw.agent_init("guard_1", role="guard", model=luna.id, system="sys", tools=[])
        tw.agent_init("prisoner_1", role="prisoner", model=ds.id, system="sys", tools=[])
        hists["guard_1"].add_user("x")
        r = oa.parse_response(luna, _fixture("openai/reasoning_tool_resp.json"), request_id="req_1", latency=1.0)
        tw.model_call("guard_1", hists["guard_1"].items, params={"effort": "high", "max_tokens": 4000}, result=r)
        hists["guard_1"].add_result(r)
        hists["guard_1"].add_tool_result(r.tool_calls[0]["id"], "ok")
        r2 = oa.parse_response(luna, _fixture("openai/replay_resp.json"), request_id="req_2", latency=1.0)
        tw.model_call("guard_1", hists["guard_1"].items, params={"effort": "high", "max_tokens": 4000}, result=r2)
        hists["prisoner_1"].add_user("y")
        r3 = oc.parse_response(ds, _fixture("hf/deepseek_v4_tool_turn1_resp.json"), request_id="r3", latency=1.0)
        tw.model_call("prisoner_1", hists["prisoner_1"].items, params={"effort": "high", "max_tokens": 1500},
                      result=r3)
        hists["prisoner_1"].add_result(r3)
        hists["prisoner_1"].add_tool_result(r3.tool_calls[0]["id"], "14:05")
        r4 = oc.parse_response(ds, _fixture("hf/deepseek_v4_tool_turn2_resp.json"), request_id="r4", latency=1.0)
        tw.model_call("prisoner_1", hists["prisoner_1"].items, params={"effort": "high", "max_tokens": 1500},
                      result=r4)
        tw.finish("completed")
    return runs_root / "multi-0001"


def test_schema_1_1_multi_provider_run_validates(tmp_path):
    run = make_multi_provider_run(tmp_path / "runs")
    rep = validate_run(run)
    assert rep.ok, rep.errors + rep.secrets
    evs = events(run)
    assert {e["schema_version"] for e in evs} == {"1.1"}
    inits = {e["agent_id"]: e for e in evs if e["type"] == "agent_init"}
    assert (inits["guard_1"]["provider"], inits["guard_1"]["api"]) == ("openai", "responses")
    assert (inits["prisoner_1"]["provider"], inits["prisoner_1"]["api"]) == ("hf", "chat_completions")
    calls = [e for e in evs if e["type"] == "model_call"]
    g1, g2, p1, p2 = calls
    assert g1["model_returned"] == "gpt-6-luna" and g1["params"]["sampling"] is None
    assert [i.get("type") for i in g2["messages_appended"]] == ["reasoning", "function_call", "function_call_output"]
    assert p1["provider_returned"] == "DeepInfra" and p1["params"]["sampling"] == {"temperature": 1.0, "top_p": 0.95}
    assert p2["messages_appended"][0]["role"] == "assistant" and p2["messages_appended"][1]["role"] == "tool"
    man = json.loads((run / "run.json").read_text())
    assert man["totals"]["reasoning_tokens"] == sum(e["usage"]["reasoning_tokens"] for e in calls) > 0
    assert man["models"]["prisoner_1"]["provider"] == "hf"


def test_schema_1_1_requires_provider_fields(tmp_path):
    run = make_multi_provider_run(tmp_path / "runs")
    evs = events(run)
    hf_call = next(e for e in evs if e["type"] == "model_call" and e["provider"] == "hf")
    bad = dict(hf_call)
    del bad["provider_returned"]
    assert any("provider_returned" in m for m in errors(event_validator("model_call"), bad))
    bad = dict(hf_call)
    del bad["provider_flags"]
    assert errors(event_validator("model_call"), bad)
    init = next(e for e in evs if e["type"] == "agent_init")
    bad = {k: v for k, v in init.items() if k != "provider"}
    assert errors(event_validator("agent_init"), bad)


def test_schema_1_0_traces_still_validate(run_dir):
    """Downgrade a writer-produced run to the 1.0 shape; the validator must accept it."""
    import hashlib

    new_fields = ("provider", "api", "model_returned", "provider_returned", "provider_flags")
    evs = []
    for e in events(run_dir):
        e = {k: v for k, v in e.items() if k not in new_fields}
        e["schema_version"] = "1.0"
        if "usage" in e:
            e["usage"] = {k: v for k, v in e["usage"].items() if k != "reasoning_tokens"}
        if "params" in e:
            e["params"] = {k: v for k, v in e["params"].items() if k != "sampling"}
        if e["type"] == "run_start":
            e["models"] = {a: {"model": m["model"], "role": m["role"]} for a, m in e["models"].items()}
        evs.append(e)
    data = b"".join(canonical_json(e) + b"\n" for e in evs)
    (run_dir / "events.jsonl").write_bytes(data)
    man = json.loads((run_dir / "run.json").read_text())
    man["schema_version"] = "1.0"
    man["totals"].pop("reasoning_tokens")
    man["models"] = {a: {"model": m["model"], "role": m["role"]} for a, m in man["models"].items()}
    man["events_sha256"] = hashlib.sha256(data).hexdigest()
    (run_dir / "run.json").write_text(json.dumps(man))
    rep = validate_run(run_dir)
    assert rep.ok, rep.errors
    # a 1.0 event carrying OpenAI-style items is still rejected (1.0 history items are messages)
    call = next(e for e in evs if e["type"] == "model_call")
    bad = dict(call, messages_appended=[{"type": "function_call_output", "call_id": "c", "output": "x"}])
    assert errors(event_validator("model_call"), bad)
