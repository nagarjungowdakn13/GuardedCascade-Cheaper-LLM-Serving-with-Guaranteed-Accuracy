# GuardedCascade

**LLM cascade serving with conformal risk control.** Each query goes first to a small model
and is escalated to larger ones only when needed. The escalation thresholds are calibrated
so that an operator-specified accuracy guarantee holds, for example:

> accuracy loss relative to always using the largest model ≤ 2%, with probability ≥ 95%

Subject to that guarantee, the system minimizes energy (joules) and latency.

> **Status: early development (Phase 0).** No experimental results exist yet. Every number
> this project ever reports will be produced by a script in this repository and backed by
> raw output under `results/`. See [PROGRESS.md](PROGRESS.md) and [PLAN.md](PLAN.md).

## Development quickstart

```bash
uv sync                     # creates .venv with dev tools
uv run pytest               # unit tests (CPU only, mock backend)
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## License

Apache-2.0
