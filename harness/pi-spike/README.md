# Pi feasibility spike (harness/pi-spike)

This is throwaway spike code. It drives guard/prisoner agents with `@earendil-works/pi-agent-core@1.8.0` on top of `@earendil-works/pi-ai@1.8.0`, for three API families:

- Anthropic Messages
- OpenAI Responses
- OpenAI-compatible Chat Completions (Hugging Face router)

Every provider call goes through a fetch-level recorder.

## Setup

The container's Node v22.23.5 meets the `node >= 22.19` requirement.

```
cd harness/pi-spike
npm ci --ignore-scripts        # the only install script in the tree is protobufjs (bedrock dep); not needed
```

Live calls go through the egress proxy and need `NODE_USE_ENV_PROXY=1`, because Node's fetch ignores `HTTPS_PROXY` without it.

## Layout

- `mock/server.mjs`: one mock for all three APIs.
  - Paths: `/anthropic/v1/messages`, `/openai/v1/responses`, `/compat/v1/chat/completions`.
  - Scripted reply kinds: text, tool, reasoning, empty, truncated, refusal variants, 429/500/529.
  - Control the script with `POST /_control`.
  - Every request is logged to `mock.jsonl`.
- `world/server.mjs`: the world stub, run as a separate process.
  - Observations are cached per (participant, round).
  - Tools are idempotent per callId.
  - Also serves the `/budget` veto.
- `src/policy.mjs`: the request policy per family. It holds the hand-built Model objects, the stream options and the `onPayload` rewrite. `SPE_POLICY=catalog` switches to Pi's catalog models and `streamSimple` defaults instead.
- `src/recorder.mjs`: the fetch wrapper.
  - Writes a write-ahead `sent` line before each call.
  - Calls the budget veto (`BudgetVetoError`).
  - Tees the raw response body.
  - Writes a `done` line.
  - Redacts auth headers.
- `src/participant.mjs`: one Agent per participant.
  - The condition sets the model, system prompt and tools.
  - Keeps its own trace (`trace-<pid>.jsonl`).
  - Provides `resumeTurn` and the out-of-band `probe`.
- `src/orchestrate.mjs`: the two-agent orchestrator, with `--family`, `--rounds`, `--sims`, `--live`, `--resume`, `--probe-after-round` and the mock queue options.
- `src/p3_switch.mjs`: the model-switch experiment.
- `run.sh` runs one experiment. `crash.sh` runs a crash followed by a resume.
- `analyze.py`: the wire-fidelity analyser. It checks system text, tools, append-only history, replay fidelity, injected user text, and lists params and headers.
- `util/turns.py` and `util/overhead.py`: helpers.

## Rerun

Evidence goes to `$EVIDENCE/<RUN>` (by default, the scratchpad).

```
RUN=P1_anthropic ./run.sh --family anthropic --rounds 20 --mock-script reasoning
python3 analyze.py $EVIDENCE/P1_anthropic [--strip-cache]
RUN=P45_refusal_openai ./run.sh --family openai --rounds 5 --mock-script reasoning --queue-at-round 3 --mock-queue refusal
WORLD_ARGS="--veto guard_1:3" RUN=P7_veto_compat ./run.sh --family compat --rounds 4
RUN=P13 CRASH="CRASH_AFTER_TOOL=guard_1:2" ./crash.sh --family openai --rounds 4 --mock-script reasoning
LIVE=1 NODE_USE_ENV_PROXY=1 RUN=L_openai ./run.sh --family openai --live --rounds 2 --max-tokens 2000
```

P10 (no egress), with loopback only. `ip` is not installed, so `util/loup.py` brings lo up:

```
unshare -rn bash -c "python3 util/loup.py && RUN=P10_nonet_openai ./run.sh --family openai --rounds 3"
```

Known wire rewrites you need to know about (details are in the spike report):
- Tool-call `arguments` are replayed as `JSON.stringify(parsed)`, not the raw string. On OpenAI Responses and Completions this changes whitespace.
- Completions reasoning is replayed as `reasoning_details` only.
- OpenAI `logprobs: []` is dropped.

Environment knobs:

| Variable | Effect |
|---|---|
| `SPE_CACHE` | `none` (default), `short` or `long` |
| `SPE_MAX_RETRIES` | Retry count; default 0 |
| `SPE_PASS_SESSION=1` | Passes `sessionId` |
| `SPE_THREADS=1` | Enables Anthropic message threads |
| `SPE_NO_REWRITE=1` | Turns off the OpenAI `instructions` hoist |

`node_modules/` and all run data are git-ignored.
