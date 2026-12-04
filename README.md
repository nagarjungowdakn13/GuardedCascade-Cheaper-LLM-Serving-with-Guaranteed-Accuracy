# GuardedCascade

**LLM cascade serving with conformal risk control.** Each query goes first to a small model
and is escalated to larger ones only when needed. The escalation thresholds are calibrated
so that an operator-specified accuracy guarantee holds, for example:

> accuracy loss relative to always using the largest model ≤ 2%, with probability ≥ 95%

Subject to that guarantee, the system minimizes energy (joules) and latency.

> **Status: under development.** Calibration (CRC + LTT), router, API, energy accounting and
> monitoring are implemented and tested on CPU with a deterministic mock backend.
> **No results on real LLMs exist yet.** Every number this project reports will be produced by
> a script in this repository and backed by raw output under `results/`. See
> [PROGRESS.md](PROGRESS.md), [PLAN.md](PLAN.md) and [docs/guarantees.md](docs/guarantees.md).

## Development quickstart

```bash
uv sync                     # creates .venv with dev tools
uv run pytest               # unit tests (CPU only, mock backend)
uv run ruff check . && uv run ruff format --check .
uv run mypy

# Try the full pipeline on the mock cascade (simulated energy; not a result):
uv run guardedcascade calibrate-mock
GC_CALIBRATION_DIR=calibration/mock uv run guardedcascade serve
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json'   -d '{"messages":[{"role":"user","content":"What is 6*7?"}],"gc_risk_alpha":0.1,"gc_risk_delta":0.1}'
```

Per request, choose a calibration profile with `gc_profile` (or header `X-GC-Profile`), or a
risk target with `gc_risk_alpha` / `gc_risk_delta` (headers `X-GC-Risk-Alpha` /
`X-GC-Risk-Delta`). The response's `guardedcascade` field reports which model answered, the
energy used and the guarantee that applies.

## License

Apache-2.0
