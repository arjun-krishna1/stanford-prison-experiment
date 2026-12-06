# stanford-prison-experiment

Simulating the Stanford Prison Experiment with LLM agents as guards and prisoners, across models, framings and environment configurations.

See [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for the design. The API access layer is in `spe/`; no simulation code or results yet.

## Setup

One-time API key and credit setup: [docs/SETUP.md](docs/SETUP.md). Run traces and the Hugging Face upload: [docs/TRACES.md](docs/TRACES.md). Then:

```bash
uv sync                          # create .venv from uv.lock
uv run pytest -q                 # offline tests
uv run python -m spe.check       # verify key, model access and cost metering
```
