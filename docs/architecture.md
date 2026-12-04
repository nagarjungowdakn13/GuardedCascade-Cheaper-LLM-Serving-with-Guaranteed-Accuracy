# Architecture

## Request path

```mermaid
flowchart LR
    C[Client<br/>OpenAI-compatible] -->|POST /v1/chat/completions| A[FastAPI app<br/>auth · size limit · validation]
    A --> P{Profile<br/>gc_profile / α, δ}
    P --> R[CascadeRouter]
    subgraph Cascade
      S0[Stage 0<br/>small model] -->|score < λ₀| S1[Stage 1<br/>medium model]
      S1 -->|score < λ₁| S2[Stage K-1<br/>largest model]
    end
    R --> S0
    S0 -->|score ≥ λ₀| ANS[Answer]
    S1 -->|score ≥ λ₁| ANS
    S2 --> ANS
    ANS --> M[Metadata<br/>stage · joules · latency · guarantee]
    R -.-> E[EnergyLedger<br/>NVML counter]
    R -.-> MON[ShiftMonitor]
    MON -.-> PR[(Prometheus /metrics)]
    M --> C
```

At each non-final stage the router generates an answer, computes difficulty signals (mean
and min token log-probability, top-k entropy, optionally self-consistency over extra
samples), maps them to a confidence score with that stage's fitted logistic `Scorer`, and
answers if `score ≥ λ_k`. The thresholds `λ` come from the active **calibration profile**.

## Offline path: from data to a guarantee

```mermaid
flowchart TB
    D[Datasets<br/>pinned revisions] --> H[Hash-based split<br/>calibration / test]
    H --> COL[experiments/collect.py<br/>run EVERY stage on EVERY example]
    COL --> REC[(records/*.jsonl<br/>answers · signals · joules · correctness)]
    REC --> SC[Scorer split → fit scorers]
    REC --> POOL[Calibration pool]
    POOL --> SEL[Selection split<br/>grid · paths · Pareto order]
    POOL --> CERT[Certification split<br/>CRC bound / LTT p-values]
    SEL --> CAL[calibrate]
    CERT --> CAL
    CAL --> PROF[(CalibrationProfile JSON<br/>λ · target · fingerprint · stage rates)]
    PROF --> SRV[guardedcascade serve]
    REC --> EXP[run_main / run_shift<br/>experiments a-d]
    EXP --> RES[(results/&lt;exp&gt;/&lt;UTC&gt;/<br/>raw + summary + meta.json)]
    RES --> PLOT[plots.py · make_paper_numbers.py]
```

Collection runs every stage on every example, so any threshold configuration can be
evaluated offline without new model calls. Collection uses concurrency 1, which makes each
call's NVML energy delta exact. The data roles are disjoint and fixed by per-example hashes:
the scorer split fits scorers, the selection split builds the candidate grid and the testing
order, and the certification split alone carries the guarantee.

## Modules

| Module | Responsibility |
|---|---|
| `types.py`, `config.py` | Frozen pydantic data types; cascade YAML (pinned 40-hex revisions for real backends); `GC_*` server settings |
| `backends/` | `Backend` ABC (`generate`, `logprobs`, `health`); deterministic `MockBackend` with fault injection; streaming `OpenAIHTTPBackend` for vLLM and llama.cpp (retries, TTFT, served-model check) |
| `signals/` | Feature extraction from token log-probs and samples; logistic `Scorer` |
| `grading/` | Answer extraction (numeric, choice, code); sandboxed execution ([security.md](security.md)) |
| `data/tasks.py` | GSM8K / MMLU / ARC / MBPP / HumanEval converters, prompts, stable hash splits, `grade()` |
| `collect.py` | All-stage collection of one example → `ExampleRecord` |
| `calibration/` | `CascadeData` + vectorized policy evaluation; CRC (`crc.py`), LTT (`ltt.py`, `pvalues.py`, `fwer.py`), grids/paths/Pareto (`grid.py`), weighted CRC for covariate shift (`weighted.py`), `calibrate()` entry point (`api.py`) |
| `router.py` | `CascadeRouter`: answer/escalate, profile selection, graceful degradation |
| `energy/` | NVML total-energy counter, power-sampling fallback, `EnergyLedger` (token-share attribution under concurrency), simulated accountant (mock only) |
| `api/` | FastAPI app, OpenAI-compatible schemas, Prometheus metrics, JSON logs, service wiring |
| `monitoring.py` | `ShiftMonitor` (escalation-rate drift test, realized-loss lower confidence bound), `recalibrate()` |
| `evaluation/` | Record arrays, data roles, baselines, experiment protocols, mock tasks, result-dir guard |
| `provenance.py` | git commit + dirty flag, hardware, package versions, written into every `meta.json` |

## Energy accounting

- **NVML** (`energy: nvml`): reads the GPU's cumulative energy counter
  (`nvmlDeviceGetTotalEnergyConsumption`, mJ) before and after each stage call. When the
  counter is unsupported, it integrates sampled power over the call instead.
- **Concurrency:** when several requests overlap, the energy measured in an interval is
  split across the requests active in it **in proportion to the tokens each generated**
  (`EnergyLedger`). Collection runs at concurrency 1, so its per-call energies are exact.
- What is measured is **whole-GPU energy**, including idle draw and other processes on a
  shared GPU. On the shared college server, collection should run when the GPU is otherwise
  idle; the hardware report records co-tenant processes.
- **Mock:** `energy: simulated` produces synthetic values that are flagged everywhere. Config
  validation forbids it with real backends, and mock runs cannot be written under `results/`.

## Failure handling

| Failure | Behaviour |
|---|---|
| Stage backend error or timeout | escalate past it (`gc_backend_errors_total`) |
| Final stage fails | return the most confident earlier answer with `degraded=true`; **not covered by the guarantee** |
| All stages fail | HTTP 503 |
| vLLM serving a different model name | `/ready` reports the stage DEGRADED with an explanation |
| Distribution shift | `gc_drift_alert` and the realized-loss LCB raise Prometheus alerts; recalibrate on recent labelled data and hot-swap the profile |
