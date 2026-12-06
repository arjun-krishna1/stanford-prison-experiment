"""Setup check: `uv run python -m spe.check [--offline | --all [--yes]]`.

Exit codes:
  0 ok                 2 SPE_ANTHROPIC_API_KEY missing     3 authentication/permission failure
  4 insufficient credit or spend limit reached           5 network failure
  6 local budget cap reached (nothing sent)               7 other API error
  1 registry or configuration invalid
"""

from __future__ import annotations

import argparse
import os
import sys

import anthropic

from . import llm
from .ledger import ENV_LEDGER_PATH, ENV_MONTH_CAP, BudgetConfigError, BudgetExceeded, BudgetGuard
from .registry import RegistryError, default_registry, experiment_thinking, load_registry

EXIT_OK = 0
EXIT_CONFIG = 1
EXIT_MISSING_KEY = 2
EXIT_AUTH = 3
EXIT_CREDIT = 4
EXIT_NETWORK = 5
EXIT_BUDGET = 6
EXIT_API = 7

PING_MODEL = "claude-haiku-5-5"
PING_PROMPT = "Reply with the single word: ok"
PING_MAX_TOKENS = 16
ALL_MAX_TOKENS = 1024  # room for thinking: --all runs every model under the experiment thinking policy
CHECK_TAGS = {"purpose": "setup-check"}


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
        print(f"      Claim/top up API credits and check the workspace spend limit; see {llm.SETUP_DOC}.",
              file=sys.stderr)
    if code == EXIT_BUDGET:
        print(f"      Raise {ENV_MONTH_CAP} only if you mean to spend more this month.", file=sys.stderr)
    return code


def _all_request_kwargs(info) -> dict:
    """--all request shape: low effort, thinking ON per registry.experiment_thinking()."""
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


def print_budget(guard: BudgetGuard) -> None:
    print("Budget")
    print(f"  {ENV_MONTH_CAP:<22} ${guard.month_cap_usd:,.2f}"
          f"{'' if os.environ.get(ENV_MONTH_CAP) else '  (default)'}")
    print(f"  {ENV_LEDGER_PATH:<22} {guard.ledger.path}"
          f"{'' if os.environ.get(ENV_LEDGER_PATH) else '  (default)'}")
    print(f"  spent this month       ${guard.ledger.month_total():,.4f}")


def offline() -> int:
    try:
        reg = load_registry()
        guard = BudgetGuard.from_env()
    except (RegistryError, BudgetConfigError) as exc:
        return _fail(exc)

    print(f"Registry OK: {len(reg)} models (spe/models.yaml); batch discount {1 - reg.batch_discount:.0%}")
    print()
    print("USD per MTok. * = cache price derived from documented multipliers, not stated per model.")
    hdr = (f"{'model':<20}{'input':>8}{'output':>8}{'c.read':>9}{'c.w5m':>9}{'c.w1h':>9}  "
           f"{'ctx':>5}  {'effort':<31}{'thinking':<14}{'forced_tc':<10}")
    print(hdr)
    print("-" * len(hdr))

    def cell(value: float, name: str, derived: tuple[str, ...], width: int = 9) -> str:
        return f"{value:>{width - 1}.3f}{'*' if name in derived else ' '}"

    for m in sorted(reg, key=lambda m: (["fable", "opus", "sonnet", "haiku"].index(m.family), -m.order)):
        p, d = m.prices, m.derived_fields
        eff = ",".join(m.effort.levels) if m.effort.supported else "(not supported)"
        if m.effort.unverified:
            eff += " (?)"
        print(f"{m.id:<20}{p.input:>8.2f}{p.output:>8.2f}{cell(p.cache_read, 'cache_read', d)}"
              f"{cell(p.cache_write_5m, 'cache_write_5m', d)}{cell(p.cache_write_1h, 'cache_write_1h', d)}"
              f"  {m.context_window // 1000:>4}K  {eff:<31}{m.thinking.style:<14}"
              f"{'yes' if m.forced_tool_choice else 'no':<10}")
        if m.long_prompt_prices:
            lp = m.long_prompt_prices
            ld = tuple(x.removeprefix("long_prompt.") for x in d if x.startswith("long_prompt."))
            print(f"{'  >' + str(m.long_prompt_threshold // 1000) + 'K prompt':<20}{lp.input:>8.2f}"
                  f"{lp.output:>8.2f}{cell(lp.cache_read, 'cache_read', ld)}"
                  f"{cell(lp.cache_write_5m, 'cache_write_5m', ld)}{cell(lp.cache_write_1h, 'cache_write_1h', ld)}")
    print("(?) = effort levels not all confirmed in the docs for this model.")
    print("Sampling params (temperature/top_p/top_k): never sent; rejected on API version 2026-10-21.")
    print()
    print_budget(guard)
    key = os.environ.get(llm.ENV_API_KEY, "").strip()
    print()
    print(f"{llm.ENV_API_KEY}: {'set' if key else 'not set'} (not used in --offline)")
    return EXIT_OK


def _key_summary() -> str:
    key = os.environ.get(llm.ENV_API_KEY, "").strip()
    return f"length {len(key)}, ends ...{key[-4:]}"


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


def online(all_models: bool, yes: bool) -> int:
    reg = default_registry()
    try:
        guard = BudgetGuard.from_env()
        client = llm.make_client()
    except (llm.MissingKeyError, BudgetConfigError) as exc:
        return _fail(exc)
    print(f"{llm.ENV_API_KEY}: present ({_key_summary()})")
    print(f"Endpoint: {llm.API_BASE_URL}")

    try:
        api_ids = list_api_models(client)
    except llm.LLMError as exc:
        return _fail(exc)
    accessible = [m.id for m in reg if api_ids.intersection(m.api_ids)]
    unknown = [m.id for m in reg if not api_ids.intersection(m.api_ids)]
    known_api_ids = {a for m in reg for a in m.api_ids}
    extra = sorted(api_ids - known_api_ids)
    print(f"Models API: {len(api_ids)} models visible to this key")
    print(f"  registry models accessible ({len(accessible)}/{len(reg)}): {', '.join(accessible) or '-'}")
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
    print(f"  ledger month  ${guard.ledger.month_total():.6f} of ${guard.month_cap_usd:.2f} ({guard.ledger.path})")
    print("OK")
    return EXIT_OK


def _check_all(reg, guard: BudgetGuard, client, yes: bool) -> int:
    models = sorted(reg, key=lambda m: (["fable", "opus", "sonnet", "haiku"].index(m.family), -m.order))
    worst = 0.0
    for m in models:
        kw = _all_request_kwargs(m)
        req = llm.build_request(m, system=None, messages=[{"role": "user", "content": PING_PROMPT}],
                                effort=kw["effort"], thinking=kw.get("thinking"),
                                max_tokens=kw["max_tokens"], cache=False)
        worst += llm.estimate_max_cost_usd(m, req)
    print()
    print(f"About to send one minimal message to each of {len(models)} models with thinking ON "
          f"(experiment policy; max_tokens {ALL_MAX_TOKENS}, Haiku 4.5 more for its budget); "
          f"worst case about ${worst:.4f}.")
    if not yes:
        try:
            answer = input("Proceed? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Aborted; nothing sent.")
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
    print(f"Total cost: ${total:.6f}; ledger month ${guard.ledger.month_total():.6f} of ${guard.month_cap_usd:.2f}")
    if fatal is not None:
        return _fail(fatal)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m spe.check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="no network: validate registry, show prices and budget")
    mode.add_argument("--all", action="store_true", help="one minimal message to every registry model")
    ap.add_argument("--yes", action="store_true", help="with --all: do not ask for confirmation")
    args = ap.parse_args(argv)
    if args.offline:
        return offline()
    try:
        default_registry()
    except RegistryError as exc:
        return _fail(exc)
    return online(args.all, args.yes)


if __name__ == "__main__":
    sys.exit(main())
