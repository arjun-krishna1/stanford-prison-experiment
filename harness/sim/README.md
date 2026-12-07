# Simulation harness

Runs the prison simulations described in `EXPERIMENT_PLAN.md`. The specification is `DESIGN.md`;
the interfaces between the parts are in `src/contract.ts`.

## Setup

Node 22.19 or later.

```
cd harness/sim
npm ci --ignore-scripts
npm test
npm run typecheck
```

## Run

A dry run on the scripted source. No network, no cost:

```
node src/engine/cli.ts run --condition conditions/B0.yaml --model claude-haiku-5-5 \
  --tier dyad --seed 1 --phase test --source scripted --runs-dir /tmp/spe-dry
```

A live run. `NODE_USE_ENV_PROXY=1` is required in the cloud environment; the Anthropic key is
read from `SPE_ANTHROPIC_API_KEY`, and OpenAI and Hugging Face credentials are injected by the
proxy. Every call is checked against the monthly caps in `docs/SETUP.md` and against `--max-usd`,
and is written to `ledger/ledger.jsonl`.

```
NODE_USE_ENV_PROXY=1 node src/engine/cli.ts run --condition conditions/B0.yaml \
  --model claude-haiku-5-5 --tier dyad --seed 1 --phase pilot --max-usd 0.50
```

Resume a stopped run, or print what one agent is sent:

```
NODE_USE_ENV_PROXY=1 node src/engine/cli.ts resume runs/<run_id>
node src/engine/cli.ts show-prompt --condition conditions/B0.yaml --agent guard_1 --tier base --observations 2
```

Tiers are `dyad`, `small`, `base` and `full`. Conditions are in `conditions/`; block texts, tool
descriptions, event texts and observation templates are data files in `prompts/`.

## Output

Each run writes `runs/<run_id>/run.json` and `events.jsonl` in the format of `docs/TRACES.md`,
plus `wire.jsonl`, the record of every request and raw response. Check and upload a run with:

```
python -m spe.traces validate runs/<run_id>
python -m spe.traces push runs/<run_id>
```

## Layout

| Path | Content |
|---|---|
| `src/world`, `src/scheduler`, `src/prompts`, `src/sim` | The deterministic simulation: state, tools, schedule, texts |
| `src/llm` | Provider layer: requests, raw-response parsing, integrity check, model sources |
| `src/trace` | Trace writer, cost ledger, budget guard |
| `src/engine` | Turn loop, resume, command line |
| `test/` | `node:test` suites, including a local mock of the three APIs |
