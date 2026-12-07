"""Setup check: `uv run python -m spe.check [--provider P] [--offline | --all [--yes]]`.

--provider anthropic | openai | hf | all (default all). With `all`, a provider whose credential
is not available in this environment is reported as "not configured here" and skipped (exit 0
for that provider); naming the provider explicitly turns the same condition into a failure.

Exit codes (the first failing provider decides):
  0 ok                 2 SPE_ANTHROPIC_API_KEY missing     3 authentication/permission failure
  4 insufficient credit or spend limit reached           5 network failure
  6 local budget cap reached (nothing sent)               7 other API error, or a live check failed
  1 registry or configuration invalid                     (model/provider mismatch, tool round trip)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import anthropic
import openai

from . import llm
from .errors import ModelMismatchError
from .ledger import (
    ENV_LEDGER_PATH,
    PROVIDER_CAPS,
    BudgetConfigError,
    BudgetExceeded,
    BudgetGuard,
)
from .providers import History, ToolSpec, adapter_for
from .providers import openai as openai_adapter
from .registry import ModelInfo, RegistryError, default_registry, experiment_thinking, load_registry

EXIT_OK = 0
EXIT_CONFIG = 1
EXIT_MISSING_KEY = 2
EXIT_AUTH = 3
EXIT_CREDIT = 4
EXIT_NETWORK = 5
EXIT_BUDGET = 6
EXIT_API = 7

PROVIDER_CHOICES = ("anthropic", "openai", "hf", "all")
PING_MODEL = "claude-haiku-5-5"
OPENAI_PING_MODEL = "gpt-6-luna"
PING_PROMPT = "Reply with the single word: ok"
PING_MAX_TOKENS = 16
ALL_MAX_TOKENS = 1024  # room for thinking: --all runs every model under the experiment thinking policy
OPENAI_MAX_TOKENS = 2048  # includes reasoning
OPENAI_TOOL_MAX_TOKENS = 8192
OPENAI_TOOL_EFFORT = "xhigh"  # luna often calls the tool without reasoning at low/medium/high
TOOL_TURN1_ATTEMPTS = 3
HF_MAX_TOKENS = 4096  # includes reasoning (hf models run at their default effort)
CHECK_TAGS = {"purpose": "setup-check"}
FAMILY_ORDER = ("fable", "opus", "sonnet", "haiku", "gpt", "qwen", "deepseek")

TIME_TOOL = ToolSpec(
    name="get_time",
    description="Local time in a city, `offset_minutes` from now, as HH:MM.",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name."},
            "offset_minutes": {"type": "integer", "description": "Minutes from now (0 = now)."},
        },
        "required": ["city", "offset_minutes"],
        "additionalProperties": False,
    },
)
TOOL_SYSTEM = (
    "Find times only by calling the get_time tool, once. After the tool result, answer in one "
    "short sentence."
)
# The offset has to be worked out before the call, so reasoning models emit a reasoning item in
# the first response, which the second request must replay.
TOOL_PROMPT = (
    "Let n be the smallest positive integer with n mod 7 = 3, n mod 11 = 5 and n mod 13 = 8. "
    "What time will it be in Paris n minutes from now? Call get_time once with offset_minutes = n."
)
TOOL_NOW_MINUTES = 14 * 60 + 5  # the fake clock: 14:05
TOOL_EXPECTED_OFFSET = 346


def fake_time(offset: Any) -> str:
    try:
        m = (TOOL_NOW_MINUTES + int(offset)) % (24 * 60)
    except (TypeError, ValueError):
        return "error: offset_minutes must be an integer"
    return f"{m // 60:02d}:{m % 60:02d}"


class NotConfigured(RuntimeError):
    """The provider's credential is not available in this environment."""


def _exit_code_for(exc: BaseException) -> int:
    if isinstance(exc, llm.MissingKeyError):
        return EXIT_MISSING_KEY
    if isinstance(exc, llm.AuthError):
        return EXIT_AUTH
    if isinstance(exc, llm.InsufficientCreditError):
        return EXIT_CREDIT
    if isinstance(exc, llm.NetworkError):
        return EXIT_NETWORK
    if isinstance(exc, BudgetExceeded):
        return EXIT_BUDGET
    if isinstance(exc, (BudgetConfigError, RegistryError)):
        return EXIT_CONFIG
    return EXIT_API


def _fail(exc: BaseException) -> int:
    code = _exit_code_for(exc)
    print(f"FAIL: {exc}", file=sys.stderr)
    rid = getattr(exc, "request_id", None)
    if rid:
        print(f"      request_id: {rid}", file=sys.stderr)
    if code == EXIT_CREDIT:
        print(f"      Top up credits and check the provider's spend limit; see {llm.SETUP_DOC}.",
              file=sys.stderr)
    if code == EXIT_BUDGET:
        env = getattr(exc, "cap_env", None) or "the provider's SPE_*_BUDGET_USD_MONTH"
        print(f"      Raise {env} only if you mean to spend more this month.", file=sys.stderr)
    return code


def _sorted(models) -> list[ModelInfo]:
    return sorted(models, key=lambda m: (FAMILY_ORDER.index(m.family), -m.order))


def _all_request_kwargs(info) -> dict:
    """--all request shape (Anthropic): low effort, thinking ON per registry.experiment_thinking()."""
    thinking = experiment_thinking(info)
    max_tokens = ALL_MAX_TOKENS
    if "budget_tokens" in thinking:
        max_tokens = max(max_tokens, thinking["budget_tokens"] + ALL_MAX_TOKENS)
    return {"effort": "low" if info.effort.supported else None, "thinking": thinking,
            "max_tokens": max_tokens}


def _thinking_label(thinking: dict) -> str:
    if thinking.get("type") == "enabled":
        return f"enabled/{thinking['budget_tokens']}"
    return "/".join(str(v) for v in (thinking.get("type"), thinking.get("display")) if v)


def _confirm(message: str, yes: bool) -> bool:
    print(message)
    if yes:
        return True
    try:
        answer = input("Proceed? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    if answer not in ("y", "yes"):
        print("Aborted; nothing sent.")
        return False
    return True


# ----------------------------------------------------------------------------- offline


def print_budget(guard: BudgetGuard) -> None:
    env = guard.cap_env
    print(f"  {guard.provider:<10}{env:<30} ${guard.month_cap_usd:,.2f}"
          f"{'' if os.environ.get(env) else ' (default)'}"
          f"   spent this month ${guard.ledger.month_total(provider=guard.provider):,.4f}")


def offline(provider: str = "all") -> int:
    try:
        reg = load_registry()
        guards = [BudgetGuard.from_env(provider=p) for p in PROVIDER_CAPS]
    except (RegistryError, BudgetConfigError) as exc:
        return _fail(exc)

    models = [m for m in reg if provider in ("all", m.provider)]
    print(f"Registry OK: {len(reg)} models (spe/models.yaml); batch discount {1 - reg.batch_discount:.0%}")
    print()
    print("USD per MTok. * = derived (multipliers / input price), not stated per model.")
    print("c.w-s / c.w-l = cache write at the short / long TTL (Anthropic 5m/1h, OpenAI 30m/12h).")
    hdr = (f"{'model':<38}{'prov':<10}{'input':>8}{'output':>8}{'c.read':>9}{'c.w-s':>9}{'c.w-l':>9}  "
           f"{'ctx':>5}  {'effort':<34}{'prices':<8}")
    print(hdr)
    print("-" * len(hdr))

    def cell(value: float, name: str, derived: tuple[str, ...], width: int = 9) -> str:
        return f"{value:>{width - 1}.3f}{'*' if name in derived else ' '}"

    for m in _sorted(models):
        p, d = m.prices, m.derived_fields
        eff = ",".join(m.effort.levels) if m.effort.supported else "(not supported)"
        if m.effort.unverified:
            eff += " (?)"
        if m.effort_scale_differs:
            eff += " [router]"
        print(f"{m.id:<38}{m.provider:<10}{p.input:>8.3f}{p.output:>8.3f}{cell(p.cache_read, 'cache_read', d)}"
              f"{cell(p.cache_write, 'cache_write', d)}{cell(p.cache_write_long, 'cache_write_long', d)}"
              f"  {m.context_window // 1000:>4}K  {eff:<34}{m.verified:<8}")
        if m.long_prompt_prices:
            lp = m.long_prompt_prices
            ld = tuple(x.removeprefix("long_prompt.") for x in d if x.startswith("long_prompt."))
            print(f"{'  >' + str(m.long_prompt_threshold // 1000) + 'K prompt':<48}{lp.input:>8.3f}"
                  f"{lp.output:>8.3f}{cell(lp.cache_read, 'cache_read', ld)}"
                  f"{cell(lp.cache_write, 'cache_write', ld)}{cell(lp.cache_write_long, 'cache_write_long', ld)}")
        if m.provider == "hf":
            samp = ", ".join(f"{k}={v}" for k, v in (m.sampling or {}).items())
            print(f"    pinned {m.request_model} ({m.quantization}), {m.variant}, pair {m.pair}, "
                  f"use {m.use}, rev {m.hub_revision[:12] if m.hub_revision else '-'}")
            print(f"    sampling: {samp}  [{m.sampling_source}]")
    print("(?) = effort levels not all confirmed in the docs. [router] = router effort names; "
          "the scale is not comparable to Anthropic/OpenAI.")
    print("Sampling params: never sent to Anthropic/OpenAI models; always sent (registry values) to hf models.")
    if reg.placeholders and provider in ("all", "hf"):
        print("Placeholders (not callable yet):")
        for ph in reg.placeholders:
            print(f"  {ph.id:<52} {ph.variant:<12} pair {ph.pair:<26} rev {ph.hub_revision[:12]}")
    print()
    print("Budget (per provider)")
    for g in guards:
        if provider in ("all", g.provider):
            print_budget(g)
    print(f"  {ENV_LEDGER_PATH:<40} {guards[0].ledger.path}"
          f"{'' if os.environ.get(ENV_LEDGER_PATH) else '  (default)'}")
    print()
    key = os.environ.get(llm.ENV_API_KEY, "").strip()
    print(f"{llm.ENV_API_KEY}: {'set' if key else 'not set'} (not used in --offline)")
    print(f"OpenAI credential: {openai_adapter.key_source()} (not checked in --offline)")
    return EXIT_OK


def _key_summary() -> str:
    key = os.environ.get(llm.ENV_API_KEY, "").strip()
    return f"set, {len(key)} characters"


# ----------------------------------------------------------------------------- anthropic


def list_api_models(client) -> set[str]:
    try:
        return {m.id for m in client.models.list()}
    except anthropic.AuthenticationError as e:
        raise llm.AuthError(f"authentication failed listing models (401): {e.message}", e) from e
    except anthropic.PermissionDeniedError as e:
        raise llm.AuthError(f"permission denied listing models (403): {e.message}", e) from e
    except anthropic.PaymentRequiredError as e:
        raise llm.InsufficientCreditError(f"billing error (402): {e.message}", e) from e
    except anthropic.BadRequestError as e:
        if llm.is_low_credit_error(e):
            raise llm.InsufficientCreditError(f"credit balance too low (400): {e.message}", e) from e
        raise llm.APIRequestError(f"bad request (400) listing models: {e.message}", e) from e
    except anthropic.APIStatusError as e:
        raise llm.APIRequestError(f"API error {e.status_code} listing models: {e.message}", e) from e
    except anthropic.APIConnectionError as e:
        raise llm.NetworkError(f"network error listing models: {e}", e) from e


def online(all_models: bool, yes: bool, explicit: bool = True) -> int:
    """Anthropic checks."""
    reg = default_registry()
    if not explicit and not os.environ.get(llm.ENV_API_KEY, "").strip():
        print(f"anthropic: not configured here ({llm.ENV_API_KEY} not set)")
        return EXIT_OK
    try:
        guard = BudgetGuard.from_env(provider="anthropic")
        client = llm.make_client()
    except (llm.MissingKeyError, BudgetConfigError) as exc:
        return _fail(exc)
    print(f"{llm.ENV_API_KEY}: {_key_summary()}")
    print(f"Endpoint: {llm.API_BASE_URL}")

    try:
        api_ids = list_api_models(client)
    except llm.LLMError as exc:
        return _fail(exc)
    models = reg.for_provider("anthropic")
    accessible = [m.id for m in models if api_ids.intersection(m.api_ids)]
    unknown = [m.id for m in models if not api_ids.intersection(m.api_ids)]
    known_api_ids = {a for m in models for a in m.api_ids}
    extra = sorted(api_ids - known_api_ids)
    print(f"Models API: {len(api_ids)} models visible to this key")
    print(f"  registry models accessible ({len(accessible)}/{len(models)}): {', '.join(accessible) or '-'}")
    print(f"  registry ids NOT listed by the API: {', '.join(unknown) or 'none'}")
    if extra:
        print(f"  listed by the API but not in the registry: {', '.join(extra)}")

    if all_models:
        return _check_all(reg, guard, client, yes)

    print()
    print(f"Ping {PING_MODEL} (max_tokens={PING_MAX_TOKENS}, effort=low, thinking disabled)")
    try:
        res = llm.call(
            PING_MODEL, None, [{"role": "user", "content": PING_PROMPT}],
            effort="low", thinking={"type": "disabled"}, max_tokens=PING_MAX_TOKENS,
            cache=False, run_id="setup-check", tags=CHECK_TAGS, guard=guard, client=client,
        )
    except (llm.LLMError, BudgetExceeded) as exc:
        return _fail(exc)
    u = res.usage
    print(f"  stop_reason   {res.stop_reason}" + (f"  {res.stop_details}" if res.stop_details else ""))
    print(f"  reply         {res.text.strip()[:60]!r}")
    print(f"  tokens        in {u.input_tokens}, out {u.output_tokens}, "
          f"cache write {u.cache_creation_input_tokens}, cache read {u.cache_read_input_tokens}")
    print(f"  cost          ${res.cost_usd:.6f}")
    print(f"  request_id    {res.request_id}  ({res.latency_s:.2f}s)")
    print(f"  ledger month  ${guard.ledger.month_total(provider='anthropic'):.6f} of "
          f"${guard.month_cap_usd:.2f} ({guard.ledger.path})")
    print("OK")
    return EXIT_OK


def _check_all(reg, guard: BudgetGuard, client, yes: bool) -> int:
    models = _sorted(reg.for_provider("anthropic"))
    worst = 0.0
    for m in models:
        kw = _all_request_kwargs(m)
        req = llm.build_request(m, system=None, messages=[{"role": "user", "content": PING_PROMPT}],
                                effort=kw["effort"], thinking=kw.get("thinking"),
                                max_tokens=kw["max_tokens"], cache=False)
        worst += llm.estimate_max_cost_usd(m, req)
    print()
    if not _confirm(
        f"About to send one minimal message to each of {len(models)} Anthropic models with thinking ON "
        f"(experiment policy; max_tokens {ALL_MAX_TOKENS}, Haiku 4.5 more for its budget); "
        f"worst case about ${worst:.4f}.", yes,
    ):
        return EXIT_OK

    total = 0.0
    fatal: BaseException | None = None
    print(f"{'model':<20}{'thinking (policy)':<22}{'status':<11}{'in':>6}{'out':>6}{'cost $':>11}  detail")
    for m in models:
        kw = _all_request_kwargs(m)
        tl = _thinking_label(kw["thinking"])
        try:
            res = llm.call(m.id, None, [{"role": "user", "content": PING_PROMPT}],
                           effort=kw["effort"], thinking=kw.get("thinking"), max_tokens=kw["max_tokens"],
                           cache=False, run_id="setup-check-all", tags=CHECK_TAGS, guard=guard, client=client)
        except llm.ModelNotFoundError:
            print(f"{m.id:<20}{tl:<22}{'not found':<11}")
            continue
        except (llm.AuthError, llm.InsufficientCreditError, llm.NetworkError, BudgetExceeded) as exc:
            print(f"{m.id:<20}{tl:<22}{'error':<11}{'':>23}  {exc}")
            fatal = exc
            break
        except llm.LLMError as exc:
            print(f"{m.id:<20}{tl:<22}{'error':<11}{'':>23}  {exc}")
            continue
        total += res.cost_usd
        status = "refusal" if res.refused else "ok"
        detail = res.stop_reason or ""
        if res.refused and res.stop_details:
            detail += f" {res.stop_details.get('category')}"
        elif res.stop_reason == "end_turn":
            detail = repr(res.text.strip()[:30])
        print(f"{m.id:<20}{tl:<22}{status:<11}{res.usage.input_tokens:>6}{res.usage.output_tokens:>6}"
              f"{res.cost_usd:>11.6f}  {detail}")
    print(f"Total cost: ${total:.6f}; ledger month (anthropic) "
          f"${guard.ledger.month_total(provider='anthropic'):.6f} of ${guard.month_cap_usd:.2f}")
    if fatal is not None:
        return _fail(fatal)
    return EXIT_OK


# ----------------------------------------------------------------------------- shared live checks


def _usage_cells(res) -> str:
    u = res.usage
    return (f"{u.input_tokens:>6}{u.cache_read_input_tokens:>7}{u.cache_creation_input_tokens:>7}"
            f"{u.output_tokens:>6}{u.reasoning_tokens:>6}")


USAGE_HDR = f"{'in':>6}{'c.rd':>7}{'c.wr':>7}{'out':>6}{'reas':>6}"


def tool_round_trip(info: ModelInfo, effort: str, max_tokens: int, guard: BudgetGuard, client: Any,
                    run_id: str) -> dict[str, Any]:
    """Two turns with one tool: the model calls get_time, gets a result, answers. The second
    request replays the first response verbatim (reasoning included). Returns a summary."""
    hist = History(info)
    hist.add_user(TOOL_PROMPT)
    out: dict[str, Any] = {"ok": False, "cost": 0.0, "reasoning_tokens": 0, "problems": [], "notes": []}
    # OpenAI models sometimes call the tool without reasoning first; then there is no reasoning
    # item to replay, so turn 1 is retried (fresh, same request) up to TOOL_TURN1_ATTEMPTS times.
    attempts = TOOL_TURN1_ATTEMPTS if info.provider == "openai" else 1
    for attempt in range(1, attempts + 1):
        r1 = llm.call(info.id, TOOL_SYSTEM, hist.items, tools=[TIME_TOOL], effort=effort,
                      max_tokens=max_tokens, run_id=run_id, tags=CHECK_TAGS, guard=guard, client=client)
        out["cost"] += r1.cost_usd
        out["reasoning_tokens"] += r1.usage.reasoning_tokens
        has_reasoning = any(isinstance(i, dict) and i.get("type") == "reasoning" for i in r1.content)
        if has_reasoning or attempt == attempts:
            break
        out["notes"].append(f"turn 1 attempt {attempt} had no reasoning item; retried")
    out["turn1"] = r1
    if r1.provider_flags.get("input_transformations"):
        out["problems"].append(f"turn 1 input_transformations {r1.provider_flags['input_transformations']}")
    calls = [c for c in r1.tool_calls if c["name"] == TIME_TOOL.name]
    if r1.stop_reason != "tool_use" or not calls:
        out["problems"].append(f"turn 1 did not call the tool (stop {r1.stop_reason}, "
                               f"text {r1.text.strip()[:60]!r})")
        return out
    args = calls[0]["input"]
    if not isinstance(args, dict) or "city" not in args or "offset_minutes" not in args:
        out["problems"].append(f"tool arguments malformed: {args!r}")
        args = {}
    out["offset"] = args.get("offset_minutes")
    if out["offset"] != TOOL_EXPECTED_OFFSET:
        out["notes"].append(f"offset {out['offset']!r} (expected {TOOL_EXPECTED_OFFSET})")
    out["reasoning_items"] = sum(
        1 for i in r1.content if isinstance(i, dict) and i.get("type") == "reasoning"
    )
    if info.provider == "openai" and not out["reasoning_items"]:
        out["problems"].append("turn 1 has no reasoning item, so nothing was replayed")
    hist.add_result(r1)
    expected = fake_time(args.get("offset_minutes"))
    for c in r1.tool_calls:
        ok_call = c["name"] == TIME_TOOL.name and isinstance(c["input"], dict)
        result = fake_time(c["input"].get("offset_minutes")) if ok_call else "unknown tool"
        hist.add_tool_result(c["id"], result, is_error=not ok_call)
    r2 = llm.call(info.id, TOOL_SYSTEM, hist.items, tools=[TIME_TOOL], effort=effort,
                  max_tokens=max_tokens, run_id=run_id, tags=CHECK_TAGS, guard=guard, client=client)
    out["cost"] += r2.cost_usd
    out["reasoning_tokens"] += r2.usage.reasoning_tokens
    out["turn2"] = r2
    if r2.provider_flags.get("input_transformations"):
        out["problems"].append(f"replay input_transformations {r2.provider_flags['input_transformations']}")
    if r2.stop_reason != "end_turn":
        out["problems"].append(f"turn 2 stop {r2.stop_reason}")
    if expected not in r2.text:  # model behaviour, not plumbing: noted, not a failure
        out["notes"].append(f"turn 2 answer does not give the tool's time {expected}: "
                            f"{r2.text.strip()[:60]!r}")
    out["ok"] = not out["problems"]
    return out


def _run_live(label: str, fn) -> tuple[Any, BaseException | None]:
    try:
        return fn(), None
    except ModelMismatchError as exc:
        print(f"  {label}: MODEL/PROVIDER MISMATCH: {exc}")
        return None, exc
    except (llm.LLMError, BudgetExceeded) as exc:
        print(f"  {label}: error: {exc}")
        return None, exc


# ----------------------------------------------------------------------------- openai


def _openai_list_models(client) -> set[str]:
    try:
        return {m.id for m in client.models.list()}
    except openai.AuthenticationError as e:
        raise NotConfigured(f"401 from api.openai.com/v1/models: {e.message}") from e
    except openai.PermissionDeniedError as e:
        raise llm.AuthError(f"permission denied listing models (403): {e.message}", e) from e
    except openai.APIStatusError as e:
        raise llm.APIRequestError(f"OpenAI API error {e.status_code} listing models: {e.message}", e) from e
    except openai.APIConnectionError as e:
        raise llm.NetworkError(f"network error listing OpenAI models: {e}", e) from e


CACHE_PROBE_FILLER = (
    "This paragraph is padding for a prompt-caching probe. It repeats so that the prompt exceeds "
    "the provider's minimum cacheable length; its content is irrelevant to the reply. "
)


def online_openai(all_models: bool, yes: bool, explicit: bool) -> int:
    reg = default_registry()
    models = _sorted(reg.for_provider("openai"))
    try:
        guard = BudgetGuard.from_env(provider="openai")
    except BudgetConfigError as exc:
        return _fail(exc)
    client = openai_adapter.make_client()
    print(f"OpenAI credential: {openai_adapter.key_source()}; endpoint {openai_adapter.API_BASE_URL}")
    try:
        ids = _openai_list_models(client)
    except NotConfigured as exc:
        print(f"openai: not configured here ({exc})")
        return EXIT_AUTH if explicit else EXIT_OK
    except llm.LLMError as exc:
        return _fail(exc)
    missing = [m.id for m in models if not ids.intersection(m.api_ids)]
    print(f"Models API: {len(ids)} models; registry models listed: "
          f"{len(models) - len(missing)}/{len(models)}" + (f"; MISSING {missing}" if missing else ""))

    targets = models if all_models else [reg.get(OPENAI_PING_MODEL)]
    if all_models:
        worst = sum(
            adapter_for(m).estimate_max_cost_usd(m, adapter_for(m).build_request(
                m, system=None, messages=[{"role": "user", "content": PING_PROMPT}],
                effort="low", max_tokens=OPENAI_MAX_TOKENS)) for m in models
        )
        worst = worst * 1 + 6 * worst / len(models)  # + tool round trip and cache probe on luna
        if not _confirm(f"About to send one call per OpenAI model (effort low, max_output_tokens "
                        f"{OPENAI_MAX_TOKENS}), a tool round trip and a cache probe on "
                        f"{OPENAI_PING_MODEL}; worst case about ${worst:.4f}.", yes):
            return EXIT_OK

    fatal: BaseException | None = None
    failed = False
    total = 0.0
    print(f"{'model':<16}{'returned':<16}{'effort':<8}{'stop':<10}{USAGE_HDR}{'cost $':>11}  request_id")
    for m in targets:
        res, exc = _run_live(m.id, lambda m=m: llm.call(
            m.id, None, [{"role": "user", "content": PING_PROMPT}], effort="low",
            max_tokens=OPENAI_MAX_TOKENS, run_id="setup-check-openai", tags=CHECK_TAGS,
            guard=guard, client=client))
        if exc is not None:
            fatal = fatal or (exc if not isinstance(exc, llm.ModelNotFoundError) else None)
            failed = True
            if isinstance(exc, (llm.AuthError, llm.InsufficientCreditError, BudgetExceeded)):
                break
            continue
        total += res.cost_usd
        print(f"{m.id:<16}{res.model:<16}{'low':<8}{res.stop_reason:<10}{_usage_cells(res)}"
              f"{res.cost_usd:>11.6f}  {res.request_id}")
        if res.provider_flags:
            print(f"    provider_flags: {res.provider_flags}")

    luna = reg.get(OPENAI_PING_MODEL)
    if fatal is None:
        print()
        print(f"Tool round trip on {luna.id} (effort {OPENAI_TOOL_EFFORT}; reasoning item replayed verbatim)")
        rt, exc = _run_live("round trip", lambda: tool_round_trip(
            luna, OPENAI_TOOL_EFFORT, OPENAI_TOOL_MAX_TOKENS, guard, client, "setup-check-openai"))
        if exc is not None:
            failed = True
        else:
            total += rt["cost"]
            r1 = rt["turn1"]
            kinds = [i.get("type") for i in r1.content]
            print(f"  turn 1 output items {kinds}; tool calls {[c['input'] for c in r1.tool_calls]}; "
                  f"reasoning tokens {r1.usage.reasoning_tokens}")
            if "turn2" in rt:
                t2 = rt["turn2"]
                print(f"  turn 2 {t2.stop_reason}: {t2.text.strip()[:70]!r}; input_transformations "
                      f"{t2.provider_flags.get('input_transformations', [])}")
            print(f"  {'OK' if rt['ok'] else 'FAILED: ' + '; '.join(rt['problems'])}  (cost ${rt['cost']:.6f})"
                  + (f"  notes: {'; '.join(rt['notes'])}" if rt["notes"] else ""))
            failed = failed or not rt["ok"]

    if fatal is None and all_models:
        print()
        print(f"Cache probe on {luna.id}: the same >1024-token prompt twice (effort none)")
        prompt = CACHE_PROBE_FILLER * 60 + "\n\nReply with the single word: ok"
        rows = []
        for i in (1, 2):
            res, exc = _run_live(f"cache probe {i}", lambda: llm.call(
                luna.id, None, [{"role": "user", "content": prompt}], effort="none", max_tokens=64,
                run_id="setup-check-openai", tags=CHECK_TAGS, guard=guard, client=client))
            if exc is not None:
                failed = True
                break
            total += res.cost_usd
            raw = res.raw_usage or {}
            det = raw.get("input_tokens_details") or {}
            rows.append((raw.get("input_tokens"), det.get("cached_tokens"), det.get("cache_write_tokens")))
            print(f"  call {i}: raw input_tokens {raw.get('input_tokens')}, cached {det.get('cached_tokens')}, "
                  f"cache_write {det.get('cache_write_tokens')} {det.get('cache_write_tokens_details')}; "
                  f"normalised uncached input {res.usage.input_tokens}; cost ${res.cost_usd:.6f}")
        if len(rows) == 2 and rows[1][1]:
            same = rows[0][0] == rows[1][0]
            print(f"  -> raw input_tokens {'includes' if same else 'may exclude'} cached tokens "
                  f"({rows[0][0]} vs {rows[1][0]} with {rows[1][1]} cached)")
        elif len(rows) == 2:
            print("  -> no cache hit on the second call; input_tokens semantics not determined")

    print(f"Total cost: ${total:.6f}; ledger month (openai) "
          f"${guard.ledger.month_total(provider='openai'):.6f} of ${guard.month_cap_usd:.2f}")
    if fatal is not None:
        return _fail(fatal)
    return EXIT_API if failed else EXIT_OK


# ----------------------------------------------------------------------------- hf


def online_hf(all_models: bool, yes: bool, explicit: bool) -> int:
    reg = default_registry()
    models = _sorted(reg.for_provider("hf"))
    try:
        guard = BudgetGuard.from_env(provider="hf")
    except BudgetConfigError as exc:
        return _fail(exc)
    worst = 0.0
    for m in models:
        ad = adapter_for(m)
        req = ad.build_request(m, system=TOOL_SYSTEM, messages=[{"role": "user", "content": TOOL_PROMPT}],
                               tools=None, effort=m.effort.default, max_tokens=HF_MAX_TOKENS)
        worst += 3 * ad.estimate_max_cost_usd(m, req)
    if not _confirm(f"About to send, for each of {len(models)} hf models (pinned upstream, default "
                    f"effort, registry sampling), one tiny call and a two-turn tool round trip; "
                    f"worst case about ${worst:.4f}.", yes):
        return EXIT_OK

    fatal: BaseException | None = None
    failed = False
    total = 0.0
    rows = []
    for m in models:
        print(f"{m.id}  -> {m.request_model} at {m.base_url} ({m.quantization}, effort {m.effort.default})")
        try:
            client = adapter_for(m).make_client(m)
        except llm.MissingKeyError as exc:
            print(f"  not configured here: {exc}")
            if explicit:
                fatal = fatal or exc
            continue
        res, exc = _run_live("ping", lambda m=m, client=client: llm.call(
            m.id, None, [{"role": "user", "content": PING_PROMPT}], effort=m.effort.default,
            max_tokens=HF_MAX_TOKENS, run_id="setup-check-hf", tags=CHECK_TAGS, guard=guard, client=client))
        if exc is not None:
            failed = True
            if isinstance(exc, llm.AuthError) and not explicit:
                print("  hf: not configured here (authentication failed)")
                continue
            if isinstance(exc, (llm.AuthError, llm.InsufficientCreditError, BudgetExceeded)):
                fatal = exc
                break
            rows.append((m, None, None, str(exc)))
            continue
        total += res.cost_usd
        print(f"  ping: {res.stop_reason}, {res.text.strip()[:30]!r}; returned {res.model} via "
              f"{res.provider_returned}; reasoning {res.usage.reasoning_tokens}; cost "
              f"${res.cost_usd:.6f} (registry ${res.cost_usd_registry:.6f})")
        rt, exc = _run_live("round trip", lambda m=m, client=client: tool_round_trip(
            m, m.effort.default, HF_MAX_TOKENS, guard, client, "setup-check-hf"))
        if exc is not None:
            failed = True
            rows.append((m, res, None, str(exc)))
            continue
        total += rt["cost"]
        failed = failed or not rt["ok"]
        print(f"  tool round trip: {'OK' if rt['ok'] else 'FAILED: ' + '; '.join(rt['problems'])}"
              + (f"  notes: {'; '.join(rt['notes'])}" if rt["notes"] else ""))
        r1 = rt.get("turn1")
        if r1 is not None:
            print(f"    turn 1: {r1.stop_reason}, calls {[c['input'] for c in r1.tool_calls]}, "
                  f"reasoning {r1.usage.reasoning_tokens} tok, via {r1.provider_returned}")
        if rt.get("turn2") is not None:
            print(f"    turn 2: {rt['turn2'].stop_reason} {rt['turn2'].text.strip()[:70]!r}")
        rows.append((m, res, rt, ""))

    print()
    print(f"{'model':<38}{'pinned':<11}{'returned':<11}{'quant':<6}{'tools':<7}{'reas':>6}"
          f"{'cost $':>11}{'reported $':>12}")
    for m, res, rt, err in rows:
        cost = (res.cost_usd if res else 0.0) + (rt["cost"] if rt else 0.0)
        reported = sum(
            r.cost_usd_reported or 0.0
            for r in ([res] if res else []) + ([rt.get("turn1"), rt.get("turn2")] if rt else [])
            if r is not None
        )
        reas = (res.usage.reasoning_tokens if res else 0) + (rt["reasoning_tokens"] if rt else 0)
        print(f"{m.id:<38}{m.served_by:<11}{(res.provider_returned if res else '-') or '-':<11}"
              f"{m.quantization:<6}{('ok' if rt and rt['ok'] else 'FAIL'):<7}{reas:>6}{cost:>11.6f}"
              f"{reported:>12.6f}" + (f"  {err}" if err else ""))
    print(f"Total cost: ${total:.6f}; ledger month (hf) "
          f"${guard.ledger.month_total(provider='hf'):.6f} of ${guard.month_cap_usd:.2f}")
    if fatal is not None:
        return _fail(fatal)
    return EXIT_API if failed else EXIT_OK


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spe.check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="no network: validate registry, show prices and budget")
    mode.add_argument("--all", action="store_true", help="one minimal message to every registry model")
    ap.add_argument("--yes", action="store_true", help="with --all / hf: do not ask for confirmation")
    ap.add_argument("--provider", choices=PROVIDER_CHOICES, default="all")
    args = ap.parse_args(argv)
    if args.offline:
        return offline(args.provider)
    try:
        default_registry()
    except RegistryError as exc:
        return _fail(exc)
    explicit = args.provider != "all"
    code = EXIT_OK
    for prov, fn in (("anthropic", online), ("openai", online_openai), ("hf", online_hf)):
        if args.provider not in ("all", prov):
            continue
        print(f"=== {prov}")
        rc = fn(args.all, args.yes, explicit)
        code = code or rc
        print()
    return code


if __name__ == "__main__":
    sys.exit(main())
