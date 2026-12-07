# Setup: API credits, key, and budget

The simulations call the Claude API with a key read from the environment variable
`SPE_ANTHROPIC_API_KEY`, the OpenAI API (section 7) and open-weight models through the Hugging
Face router (section 8). Every call is metered into a local ledger and blocked once that
provider's monthly cap is reached. Follow steps 1-4 once for Anthropic.

## 1. Claim the subscriber API credits

1. On claude.ai (in a browser, not the app): **Settings → Billing → API credits**. On a Team
   plan an owner does this under **Organization settings → Billing**.
2. Link the plan to a Claude Console organization where you are an Admin or Billing member.
   Pick the organization you will use for this project: a plan links to only one, and after
   that only Anthropic support can change it.
3. Things to know:
   - Max, Ultra and Team plans include monthly API credits. You can claim them 7 days after
     subscribing. If no API credits section shows after that, contact support.
   - Credits arrive each month and do not roll over.
   - Credits pay for the Claude API only, not for Claude Code.

## 2. Create a workspace and key in the Console

1. In the Console (platform.claude.com) for that organization, create a workspace just for this
   project, e.g. `stanford-prison-experiment`.
2. Set a **workspace spend limit** a little above the monthly credit amount. This is the hard
   backstop if the local budget guard is misconfigured.
3. In that workspace, create an API key (Settings → API keys). Copy it once; you cannot see it
   again.

## 3. Add the key to the cloud environment

1. In the Claude Code session's title bar, open the cloud environment menu, choose the
   environment named **`stanford-prison-experiment`** (not Default), and click **Edit**.
   `api.anthropic.com` is already on its allowed hosts.
2. Add an **environment variable** named `SPE_ANTHROPIC_API_KEY` with the key as its value.
   Anthropic keys cannot be stored as network secrets there, and network secrets are never
   added to requests to api.anthropic.com.
3. Note: an environment variable is readable by every session and every command run in that
   environment. That is why the key should belong to its own workspace with a spend limit.
   Revoke it in the Console if it leaks.
4. Start a **new session** on that environment; running sessions do not see new variables.

The environment's setup script, which installs dependencies from `uv.lock` when a container
starts, is kept in the repo as [`scripts/cloud_setup.sh`](../scripts/cloud_setup.sh). That
file is a copy of the script saved on the `stanford-prison-experiment` cloud environment; if
you change one, change the other.

Why not `ANTHROPIC_API_KEY`? Claude Code itself runs in this container and uses the standard
`ANTHROPIC_*` variables (base URL, auth) for its own connection, so a key under that name could
be picked up by Claude Code or override its settings. A separate name keeps the experiment's
key and spending isolated: `spe` reads only `SPE_ANTHROPIC_API_KEY`, always talks to
`https://api.anthropic.com`, and ignores `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
`ANTHROPIC_BASE_URL` and `ANTHROPIC_CUSTOM_HEADERS`.

## 4. Check it

```bash
uv sync
uv run python -m spe.check --provider anthropic        # key, model access, one tiny Haiku 5.5 call
uv run python -m spe.check --provider anthropic --all  # one tiny call per Claude model (asks first)
uv run python -m spe.check --provider openai --all --yes   # section 7
uv run python -m spe.check --provider hf --yes             # section 8
uv run python -m spe.check                     # all providers (default --provider all)
uv run python -m spe.check --offline           # no network: registry, prices, budget settings
```

With `--provider all`, a provider whose credential is not available here (no
`SPE_ANTHROPIC_API_KEY`; a 401 from OpenAI's or the router's API) is reported as "not
configured here" and does not fail the check; name the provider to make that a failure.
The key itself is never shown, only "set, N characters". Exit codes (the first failing
provider decides): 0 ok, 2 key missing, 3 key rejected (401/403), 4 no credit or spend limit
reached, 5 network, 6 local budget cap reached, 7 other API error or a failed live check
(wrong model or upstream answered, tool round trip failed), 1 bad configuration.

## 5. Budget settings and the ledger

**Two caps, in order of authority.** The Console **workspace spend limit** (step 2) is the
authoritative cap: Anthropic enforces it no matter what happens in this container. The local
budget guard in `spe` is the second line: it refuses calls before they are sent, based on the
ledger.

| Variable | Default | Meaning |
|---|---|---|
| `SPE_BUDGET_USD_MONTH` | `100` | Anthropic: calls are refused once this month's (UTC) Anthropic ledger costs plus the next call's worst case would exceed this. Ledger lines without a `provider` field (written before OpenAI support) count as Anthropic. |
| `SPE_OPENAI_BUDGET_USD_MONTH` | `50` | The same for OpenAI calls. |
| `SPE_HF_BUDGET_USD_MONTH` | `20` | The same for open-weight models (provider `hf`). |
| `SPE_LEDGER_PATH` | `ledger/ledger.jsonl` | Append-only JSONL, one line per API call (time, run id, tags, model, tokens, cost, stop reason, request id). |

Set these as environment variables in the same place as the key. A per-run cap is passed in
code: `BudgetGuard.from_env(provider="openai", run_cap_usd=5.0)`; it counts the whole run.

**Commit and push the ledger after every run.** Cloud containers are temporary: when one is
replaced, any ledger lines that were not pushed are lost, and the local guard then
undercounts the month's spending. `ledger/ledger.jsonl` is tracked in git for this reason, and
`.gitattributes` sets `merge=union` on it so ledgers from parallel sessions merge without
conflicts. Run logs go in `runs/`, which is not tracked.

The ledger is computed from list prices in `spe/models.yaml` (for hf models: the router's
reported per-call cost, with the list-price cost recorded next to it); compare it with each
provider's usage page now and then. Runs that execute in parallel can overshoot a cap by the calls
already in flight.

## 6. Traces (Hugging Face)

Each run writes `runs/<run_id>/` (format: [TRACES.md](TRACES.md)). To upload finished runs to
the private dataset `arjun-krishna1/spe-agent-traces`:

```bash
uv run python -m spe.traces status            # local runs vs the Hub index
uv run python -m spe.traces push --dry-run    # what would be uploaded
uv run python -m spe.traces push              # validate, then one commit with all new runs
```

The Hugging Face token is **not** an environment variable: it is saved as a network secret
for `huggingface.co` on the `stanford-prison-experiment` cloud environment, and the proxy adds
it to requests. It must be a token with write access to datasets under the owner's namespace
(`arjun-krishna1`); with a read-only token, push fails with "token lacks write access" (exit 3).

## 7. OpenAI

The OpenAI key is saved as a **network secret** for `api.openai.com` on the
`stanford-prison-experiment` cloud environment; the proxy adds it to requests. There is
nothing to export: `spe` sends the placeholder key `proxy-injected` (or the value of
`SPE_OPENAI_API_KEY` if that is set, e.g. on a machine without the proxy) and never reads
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` or
`OPENAI_CUSTOM_HEADERS`. Spending is billed to the OpenAI account that owns the key, not to the
Claude API credits; the OpenAI project's own spend limit is the authoritative cap and
`SPE_OPENAI_BUDGET_USD_MONTH` (default 50) is the local one.

Request policy (spe/providers/openai.py): Responses API, explicit `reasoning.effort` with
`summary: "auto"`, `store: false` with encrypted reasoning included so histories are replayed
statelessly (never `previous_response_id`), no temperature/top_p/seed (rejected by these
models), tool_choice auto, tools `strict: false` unless asked. Prompt caching is automatic on
OpenAI and cannot be turned off. OpenAI prices in `spe/models.yaml` come from search-engine
snippets of the pricing pages (`verified: snippet`); the API does not report cost.

## 8. Open-weight models (Hugging Face router)

Open-weight models (provider `hf`) are called through the OpenAI-compatible Chat Completions
API at `https://router.huggingface.co/v1` for pilots; the confirmatory runs will use a
self-hosted vLLM/SGLang endpoint (the registry entry's `base_url`, `served_by: self_hosted`).
The Hugging Face token is saved as network secrets for `huggingface.co` and
`router.huggingface.co`; `spe` sends the placeholder `proxy-injected`. The owner's PRO plan
includes a small amount of monthly inference credit; beyond that, prepaid credits on the
Hugging Face account are used. `SPE_HF_BUDGET_USD_MONTH` (default 20) is the local cap, and the
router reports each call's cost, which is what the ledger records.

Each router entry is pinned to one upstream with the model-id suffix (`Qwen/Qwen3.8-27B:deepinfra`)
because upstreams serve different quantisations; the router never replaces a pinned upstream,
and `spe` checks the `provider` and `model` of every response (ModelMismatchError otherwise).
Unlike the closed providers, sampling settings are always sent, from the registry (each model
card's recommendation), and are identical for both variants of a pair. Effort names are the
router's (`effort_scale_differs: true`); the default effort is used unless a study says
otherwise. The abliterated copies are listed under `placeholders` with pinned revisions; they
were made from earlier revisions of their originals, and the originals have since changed their
chat template (Qwen3.8-27B on 2026-11-07, DeepSeek-V4.1-Flash on 2026-11-10), which matters when
both variants are self-hosted.
