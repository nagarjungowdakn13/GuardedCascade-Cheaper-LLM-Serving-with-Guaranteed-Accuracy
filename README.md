# GuardedCascade

**LLM cascade serving with distribution-free accuracy guarantees.**

GuardedCascade sends each query to a small language model first and escalates to larger
ones only when needed. The escalation thresholds are calibrated with **conformal risk
control (CRC)** and **Learn-then-Test (LTT)**, so an operator-specified guarantee holds in
finite samples:

> accuracy loss relative to always using the largest model ≤ α (e.g. 2%),
> with probability ≥ 1 − δ (e.g. 95%)

Subject to that guarantee, the cascade minimizes **measured GPU energy (joules)** and
latency. It ships as an OpenAI-compatible HTTP service with Prometheus metrics, a
distribution-shift monitor, and graceful degradation.

> [!IMPORTANT]
> **Project status (2026-12-04).** The software is complete and tested on CPU: calibration,
> router, API, energy accounting, monitoring, experiment pipeline, Docker/compose stack and
> paper tooling. **No experiments on real LLMs have been run yet**, because they need a GPU
> host. The only results in this repository are a [synthetic validation](#results) of the
> statistics code. Every number this project reports comes from a script in this repository,
> with raw output under [`results/`](results/). The GPU work still to do is listed step by
> step in [HARDWARE_TODO.md](HARDWARE_TODO.md).

## Why

Large models are expensive to run, and many queries don't need them. Cascades exploit this
but usually tune their escalation thresholds by hand, with no control over how much
accuracy they give up, so a threshold that works on a dev set can quietly lose accuracy in
production. GuardedCascade treats escalation as a **risk-control problem**:

- **Loss**: `ℓ = 1[cascade answer wrong AND largest model right]`. Its expectation
  upper-bounds the accuracy drop relative to always-largest.
- **CRC** gives `E[risk] ≤ α`. **LTT** gives `P(risk ≤ α) ≥ 1 − δ`, valid for
  multi-stage cascades with a non-monotone loss. The configuration is selected on a
  separate data split, so the guarantee is not invalidated by search.
- The cheapest certified configuration is served. The guarantee and the energy used are
  returned with every response.

Exact statements, assumptions and proofs: [docs/guarantees.md](docs/guarantees.md).

## How it works

```mermaid
flowchart LR
    Q[query] --> S0[small model]
    S0 -->|confident: score ≥ λ₀| A[answer + guarantee + joules]
    S0 -->|else| S1[medium model]
    S1 -->|score ≥ λ₁| A
    S1 -->|else| S2[largest model] --> A
    CAL[(calibration profile λ<br/>CRC / LTT, certified offline)] -.-> S0 & S1
```

Difficulty signals come from the model's own output (mean and min token log-probability,
top-k entropy, optionally self-consistency over extra samples, with their cost counted).
A logistic scorer per stage turns them into a confidence score, and `λ` comes from the
calibration profile. Full design: [docs/architecture.md](docs/architecture.md).

## Quickstart (CPU, mock cascade: no GPU, no model downloads)

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.11.

```bash
git clone https://github.com/<owner>/guardedcascade.git && cd guardedcascade
uv sync                                         # .venv with dev tools
uv run guardedcascade calibrate-mock            # certify profiles on simulated data -> calibration/mock/
GC_CALIBRATION_DIR=calibration/mock GC_DEFAULT_PROFILE=a0.1-d0.1 uv run guardedcascade serve
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 6*7?"}],
  "gc_risk_alpha": 0.1, "gc_risk_delta": 0.1 }'
```

The response is a standard chat completion plus a `guardedcascade` object: which stage
answered, escalations, energy (`energy_source: "simulated"` on the mock), latency, a
per-stage trace, and the guarantee that applies. The mock's energy figures are simulated
and are **not results**.

Any OpenAI client works, including streaming:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused-unless-GC_API_KEYS-set")
r = client.chat.completions.create(
    model="guardedcascade",
    messages=[{"role": "user", "content": "What is 6*7?"}],
    extra_body={"gc_profile": "a0.1-d0.1"},
)
print(r.choices[0].message.content, r.model_extra["guardedcascade"]["answered_by"])
```

With `stream=True` the answer arrives as standard `chat.completion.chunk` events, and the
final chunk carries usage and the `guardedcascade` metadata. The cascade has to score a
stage's full answer before choosing it, so streaming is for client compatibility: it
doesn't lower time to first token.

### Docker (router + Prometheus + Grafana)

```bash
cp .env.example .env                  # then set GRAFANA_ADMIN_PASSWORD (and optionally GC_API_KEYS)
mkdir -p calibration/mock
GC_UID=$(id -u) docker compose --profile setup run --rm calibrate   # one-off mock calibration
docker compose up -d                  # API :8000 · Prometheus :9090 · Grafana :3000
```

Grafana opens with the provisioned *GuardedCascade* dashboard (traffic per stage, energy
per request, latency, drift and realized-loss alerts). Prometheus loads the alert rules in
[`deploy/prometheus/alerts.yml`](deploy/prometheus/alerts.yml).

The `gpu` profile adds vLLM model servers and an NVML-enabled router (see
[HARDWARE_TODO.md](HARDWARE_TODO.md)). Every port binds to 127.0.0.1.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat, streaming or not. Pick a guarantee with `gc_profile`, or `gc_risk_alpha` / `gc_risk_delta` (also as `X-GC-*` headers). |
| `GET /v1/models` | `guardedcascade` (the routed cascade) and each stage name |
| `GET /v1/gc/profiles` | certified calibration profiles: thresholds, target, guarantee text, data fingerprint |
| `POST /v1/gc/feedback` | `{"profile": ..., "loss": 0 or 1}`: labelled outcomes feed the realized-loss monitor |
| `GET /v1/gc/monitor` | shift-monitor status per profile |
| `GET /health`, `/ready` | liveness; readiness with per-stage status and explanations |
| `GET /metrics` | Prometheus metrics (`gc_*`) |

### Configuration (`GC_*` environment variables or `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GC_CASCADE_CONFIG` | `configs/cascade.mock.yaml` | cascade YAML (stages, backends, pinned revisions, energy source) |
| `GC_CALIBRATION_DIR` | `calibration` | directory with `profiles/*.json` and `scorers.json` |
| `GC_DEFAULT_PROFILE` | `default` | profile used when a request names none |
| `GC_HOST` / `GC_PORT` | `127.0.0.1` / `8000` | bind address |
| `GC_API_KEYS` | *(empty: auth off)* | comma-separated bearer tokens required on `/v1/*` |
| `GC_REQUEST_TIMEOUT_S` | `120` | per-request timeout |
| `GC_MAX_REQUEST_BYTES` | `1000000` | request size limit |
| `GC_LOG_LEVEL` | `INFO` | JSON logs to stdout (no prompt or completion text) |
| `GC_SANDBOX` / `GC_SANDBOX_IMAGE` | `process` / `python:3.12-slim` | code-grader isolation (`docker` for containers); process environment only, not `.env` |

See [.env.example](.env.example).

## Results

**Only one experiment has been run: synthetic validation of the statistics code**
([`results/synthetic_guarantee/20261204T130220Z/`](results/synthetic_guarantee/20261204T130220Z/),
commit `4427ed6`, CPU). It uses synthetic data with known ground-truth risk: 200
calibration draws per setting, n = 1000, and true risk measured on 200k test points. It
checks that the guarantees are implemented correctly. **It says nothing about real LLM
cascades.**

| Check (three-stage scenario) | Target | Observed |
|---|---|---|
| CRC mean true risk | ≤ α = 0.02 / 0.05 / 0.10 | 0.0131 / 0.0365 / 0.0801 |
| LTT violation frequency, all settings | ≤ δ = 0.10 | ≤ 1.0% |

![Synthetic validation](results/synthetic_guarantee/20261204T130220Z/figures/synthetic_three_stage.png)

*Synthetic data. Left: mean realized risk vs. target α (it should lie under the diagonal).
Right: frequency of draws with risk > α (LTT must stay under δ). The values plotted are in
the [CSV](results/synthetic_guarantee/20261204T130220Z/figures/synthetic_three_stage.csv) next
to the figure.*

Experiments (a) guarantee validity, (b) energy vs. baselines, (c) distribution shift,
(d) signal ablation and (e) overhead/load on real models are **not run yet**. Protocol:
[docs/experiments.md](docs/experiments.md). Runbook: [HARDWARE_TODO.md](HARDWARE_TODO.md).

## Repository layout

```
src/guardedcascade/   library + service (calibration/, backends/, router.py, api/, energy/, ...)
experiments/          seeded, config-driven experiment scripts -> results/<exp>/<UTC>/
configs/              cascade YAMLs (pinned model revisions), datasets, experiment configs
results/              raw results + meta.json (commit, hardware, packages) + figures with CSVs
deploy/               Prometheus config/alerts, Grafana provisioning + dashboard
loadtest/             locust load test
paper/                LaTeX skeleton; numbers generated from results/ by make_numbers.py
scripts/              hardware report, remote setup, vLLM launch (shared-server safe)
docs/                 guarantees, architecture, experiments, security
HARDWARE_TODO.md      the remaining work: every step that needs a GPU host
```

## Development

```bash
uv sync --extra experiments --extra loadtest
uv run pytest -m "not slow"        # quick loop (~15 s); full suite: uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

See [CONTRIBUTING.md](CONTRIBUTING.md). CI runs lint, strict typing, the full test suite
on Python 3.11 and 3.12, an image build with a container smoke test, the docker-sandbox
tests, and a paper build.

## Limitations

- The guarantees assume **exchangeable** calibration and deployment queries, and they are
  *marginal* over queries, not per query. Under shift they can fail. The monitor detects
  escalation-rate drift and realized-loss violations, and weighted CRC and recalibration
  are provided as mitigations (experiment c).
- The vs-largest loss is conservative: it ignores queries where the cascade is right and
  the largest model is wrong.
- A guarantee applies only to the exact models, prompts, sampling settings and scorers it
  was calibrated with. Profiles carry a data fingerprint, and the router checks stage
  names.
- Energy is measured for the whole GPU, including idle draw and any co-tenants on a shared
  GPU.
- Degraded answers (final stage unavailable) are flagged and are **not** covered by the
  guarantee.

## Citing

See [CITATION.cff](CITATION.cff). The paper is in preparation ([paper/](paper/)).

## License

[Apache-2.0](LICENSE)
