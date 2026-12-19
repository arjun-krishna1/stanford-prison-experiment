# Simulation harness

This TypeScript program runs the simulations in the [experiment plan](../../EXPERIMENT_PLAN.md).
See the [design](DESIGN.md) and [interfaces](src/contract.ts) for implementation details.

## Setup

Use Node.js 22.19 or later. Start at the repository root and run the following
commands. Stay in `harness/sim` through the run examples.

```bash
cd harness/sim
npm ci --ignore-scripts
npm test
npm run typecheck
```

## Inspect a prompt

Print a guard's instructions, tools and first two observations using scripted agents.

```bash
node src/engine/cli.ts show-prompt --condition conditions/B0.yaml --agent guard_1 --tier base --observations 2
```

## Run

Choose a tier with `--tier` (`dyad`, `small`, `base` or `full`). See the
[tier sizes](src/scheduler/tiers.ts), [conditions](conditions/) and [prompt files](prompts/).

### Scripted demo

This runs locally without API calls or charges. It writes under `runs/demo` at
the repository root.

```bash
node src/engine/cli.ts run --condition conditions/B0.yaml --model claude-haiku-5-5 \
  --tier dyad --seed 1 --phase test --source scripted --runs-dir ../../runs/demo
```

### Live API run

**Live mode incurs charges and is the default if you omit `--source`.**
Follow the [provider and budget setup](../../docs/SETUP.md) first. The CLI requires
`NODE_USE_ENV_PROXY=1` for live runs. This example uses `SPE_ANTHROPIC_API_KEY`
and sets a per-run budget of $0.50 in addition to the provider's monthly cap.
For OpenAI and Hugging Face, the simulator expects the configured proxy to
supply credentials.

```bash
NODE_USE_ENV_PROXY=1 node src/engine/cli.ts run --condition conditions/B0.yaml \
  --source live --model claude-haiku-5-5 --tier dyad --seed 1 --phase pilot --max-usd 0.50
```

### Resume a stopped run

Set `RUN_DIR` to the absolute directory printed after `dir=` in the run summary.
Resuming a live run can incur further charges.

```bash
NODE_USE_ENV_PROXY=1 node src/engine/cli.ts resume "${RUN_DIR:?Set RUN_DIR to the run directory}"
```

## Output

By default, each run gets a directory under `runs/` at the repository root.
Use `--runs-dir` to change the parent directory. Both modes write a manifest
(`run.json`) and an event log (`events.jsonl`). Live runs also record requests
and raw responses in `wire.jsonl`.

To validate and score the scripted demo, return to the repository root and use
[uv](https://docs.astral.sh/uv/).

```bash
cd ../..
uv sync --locked
uv run python -m spe.traces validate runs/demo/*
uv run python -m spe.metrics runs/demo
```

The [trace guide](../../docs/TRACES.md) covers the schema and optional upload to
Hugging Face.

## Layout

| Path | Content |
|---|---|
| `src/world`, `src/scheduler`, `src/prompts`, `src/sim` | Simulation state, tools, schedule and text |
| `src/llm` | Provider requests, response parsing, integrity checks and model sources |
| `src/trace` | Trace writer, cost ledger and budget checks |
| `src/engine` | Turn loop, resume and command line |
| `test/` | Test suites, including local mocks of the three APIs |
