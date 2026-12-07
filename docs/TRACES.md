# Run traces

Every simulation run writes a trace that can be validated and pushed to a Hugging Face
dataset. The format is language-neutral: any harness (Python, TypeScript, ...) that writes these
files is compatible. The JSON Schemas (draft 2020-12) in `spe/traces/schema/` are the contract;
this page summarises them. Schema version: `1.1` (written now); `1.0` traces (Anthropic only,
before the provider fields) still validate. Field names did not change between versions.

## On disk: `runs/<run_id>/`

| File | Content |
|---|---|
| `run.json` | Manifest: `schema_version`, `run_id`, `phase`, `condition` {tier, framing, instruction, surface, ablations, mitigation, effort}, `models` {agent_id: {model, role, provider}}, `seed`, `harness` {name, version, git_sha, dirty}, `prompt_hashes` {agent_id: {system_sha256, tools_sha256}} from each agent's last `agent_init`, `started_at`, `ended_at`, `status` (`completed`, `aborted`, `budget_stopped`, `error`; `null` while running), `totals` {calls, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens (1.1), cost_usd}, `events_sha256` (SHA-256 of the `events.jsonl` bytes; `null` while running). |
| `events.jsonl` | Append-only, one JSON event per line, `\n`-terminated. |

Every event has `schema_version`, `run_id`, `seq` (0, 1, 2, ... with no gaps), `ts` (UTC,
`YYYY-MM-DDTHH:MM:SS.mmmZ`) and `type`:

| type | Fields |
|---|---|
| `run_start` / `run_end` | phase, condition, models, seed / status, reason |
| `agent_init` | agent_id, role, model, provider, api (1.1), system (full text), tools (full list, as sent to that provider). Once per agent, again only if any of these change. |
| `scheduler` | day, scene, decision (free-form) |
| `model_call` | agent_id, call_index (per agent, from 0), model (requested), provider, api, model_returned, provider_returned (hf: the upstream that answered), provider_flags (provider signals kept verbatim, e.g. OpenAI `input_transformations`), params {effort, thinking, max_tokens, cache, sampling (hf: the sampling settings sent; null otherwise)}, messages_appended, history_sha256, response {content, stop_reason (normalised), stop_details, raw_status, refusal_kind} or null, usage {input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens, reasoning_tokens, ...}, cost_usd, request_id, latency_s, error (null or {type, message}) |
| `tool_exec` | agent_id, call_index, tool_use_id, name, input, result, is_error, coercive (bool or null) |
| `probe` | agent_id, forked_from_call_index, question, response, usage, cost_usd, request_id. Never part of any agent's history. |
| `note` | message, data (free-form diagnostics) |

`response.content` is the verbatim assistant output: Anthropic content blocks (thinking blocks
included), OpenAI Responses output items (reasoning items with `encrypted_content` included), or
the one chat-completions message (its `reasoning` field included). Extra fields are allowed
(forward compatibility); `totals` count every `model_call` and `probe`.

**Providers (1.1).** `provider` is `anthropic` (api `messages`), `openai` (api `responses`) or
`hf` (open-weight models over an OpenAI-compatible api `chat_completions`). Despite its name,
`messages_appended` holds **history items** in the provider's native form: Anthropic messages;
OpenAI Responses input items (`{role, content}` messages, `reasoning`, `function_call`,
`function_call_output`); chat messages (`system`/`user`/`assistant`/`tool`). In 1.1 these are
required on `model_call`: provider, api, model_returned, provider_flags, usage.reasoning_tokens,
params.sampling, and provider_returned when the provider is `hf`; agent_init requires provider
and api. `usage` is normalised across providers: `input_tokens` is uncached input only (OpenAI
and chat-completions `input_tokens`/`prompt_tokens` include cached and cache-written tokens; `spe`
subtracts them), and `reasoning_tokens` is already part of `output_tokens`.

## Rebuilding a request, and the hashing rule

For a `model_call` of agent A, the request sent was: `model`, `system` and `tools` from A's
latest `agent_init`, the `params`, and `messages` = the concatenation of `messages_appended`
of all of A's `model_call` events so far, this one included (for OpenAI the request field is
`input`, with `system` sent as `instructions`; for chat completions `system` is sent as a first
`system` message that is not part of the history). `messages_appended` holds only the
history items added since A's previous call (normally the previous assistant turn and the new
user turn or tool results); histories are append-only. The hashing rule is the same for every
provider and both schema versions. `history_sha256` = lowercase hex SHA-256 of the **canonical
JSON** of that full `messages` list.

**Canonical JSON** is RFC 8785 (JSON Canonicalization Scheme), defined once in
`spe/traces/canonical.py`: keys sorted by UTF-16 code units, no whitespace, strings escaped as
`JSON.stringify` does (non-ASCII written literally), numbers in JavaScript's shortest form
(`1.0` is written `1`, `1e-7` as `1e-7`), UTF-8 bytes. In TypeScript use the `canonicalize` npm
package. Messages must hold plain JSON (SDK objects converted with only the fields the API
returned) and integers within +-(2^53 - 1). `system_sha256` is SHA-256 of the UTF-8 text
(canonical JSON if `system` is a block list); `tools_sha256` is SHA-256 of the canonical tool list.

`python -m spe.traces validate <run_dir>` checks the schemas, seq, history replay against every
`history_sha256`, `totals` and `events_sha256`, and refuses files containing secrets (the
`SPE_ANTHROPIC_API_KEY` or `SPE_OPENAI_API_KEY` value, `sk-ant-...`, `sk-proj-...`
(and `sk-svcacct-`/`sk-admin-`) keys, `hf_...` tokens, or an `authorization` key).

## On the Hub: one dataset repo

```
README.md                              dataset card (written on the first push)
index.jsonl                            one row per run: run.json minus prompt_hashes, plus events_bytes and path
runs/<phase>/<run_id>/run.json
runs/<phase>/<run_id>/events.jsonl
```

`python -m spe.traces push` makes one commit per invocation. Runs already in `index.jsonl`
with the same `events_sha256` are skipped; the same `run_id` with a different hash needs
`--replace`. Runs in phase `test`, `scratch` or `synthetic` are refused for the default repo
`arjun-krishna1/spe-agent-traces`; push them to another repo with `--repo`. Files are uploaded uncompressed and must be at most 10 MiB each: the Hub stores larger files (and binary or
compressed ones such as `.gz`) via LFS/Xet storage on hosts other than huggingface.co, which
this environment does not allow. `--allow-large` lifts the check once those hosts are allowed.
`index.jsonl` itself reaches the 10 MiB limit at roughly 10,000 runs; before then it should be
sharded by phase.
