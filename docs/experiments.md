# Experiments

Every number in the README or the paper comes from a script below, run on real hardware,
with raw output under `results/<experiment>/<UTC timestamp>/` next to a `meta.json` holding
the git commit (and dirty flag), hardware, package versions and the full config.

> **Status (2026-12-04): only the synthetic validation has been run**
> (`results/synthetic_guarantee/`). It checks the statistics code on synthetic data, not
> LLM cascades. Experiments (a)–(e) on real models have **not been run** and need the GPU
> host; the step-by-step runbook is [HARDWARE_TODO.md](../HARDWARE_TODO.md). All scripts
> are tested end to end on the mock cascade (`tests/test_experiments_smoke.py`). Mock
> output goes to `scratch/` and is refused under `results/`.

## Data and roles

| Role | Source | Used for |
|---|---|---|
| calibration split | `assign_split(task, id)`: a sha256 of the example id, fixed seed, documented in `configs/datasets.yaml` | everything below except the test split |
| ↳ scorer split | `scorer_frac` (default 20%) of the calibration split, chosen by hash | fitting the per-stage logistic scorers and the prompt-router baseline |
| ↳ calibration pool | the rest of the calibration split | `calibrate()`: its own selection/certification split (`select_frac`) |
| test split | the remaining examples | evaluation only; **never** used to fit or choose anything |

Datasets and models are pinned to exact revisions (`configs/datasets.yaml`, cascade YAML).
The default tasks are GSM8K (numeric), MMLU and ARC-Challenge (multiple choice), and MBPP
(code, graded in the sandbox).

**Collection** (`experiments/collect.py`) runs **every** stage on **every** example, with
greedy decoding plus `k` self-consistency samples, and stores answers, signals, correctness,
joules, latency and tokens. All policies can then be evaluated offline. Requests run one at
a time, so each NVML energy delta belongs to exactly one call.

## Experiments

| | Question | Script / config | Output |
|---|---|---|---|
| synthetic | Do CRC and LTT achieve their guarantees on data with known ground truth? | `synthetic_guarantee.py` · `configs/experiments/synthetic_guarantee.yaml` | `results/synthetic_guarantee/` (**run**) |
| (a) | Is the realized loss on held-out queries ≤ α (CRC: in expectation; LTT: with prob. ≥ 1−δ)? | `run_main.py` · `main.yaml` (`guarantee`) | `guarantee.jsonl`, figure `a_risk_vs_target` |
| (b) | Energy and latency vs. target, against baselines at matched cost | `run_main.py` (`tradeoff`) | `tradeoff.jsonl`, `b_tradeoff_{ltt,crc}` |
| (c) | What happens under distribution shift, and do mitigations work? | `run_shift.py` · `shift.yaml` | `shift.jsonl`, `c_shift` |
| (d) | Which difficulty signals matter? | `run_main.py` (`ablation`) | `ablation.jsonl`, `d_ablation` |
| (e1) | Router overhead per request | `bench_overhead.py` | `overhead.json`, `e_overhead` |
| (e2) | Throughput and latency under load | `loadtest/locustfile.py` | locust CSV/HTML |

### (a) Guarantee validity
Scorers and calibration settings are fixed first, using the scorer split. Then
`calibration pool ∪ test` is re-split at random `guarantee_trials` times (default 200, with
`cal_frac` = 0.5). Each re-split is calibrated and evaluated on its held-out part. This is
the standard conformal evaluation protocol and tunes nothing. We report the mean realized
risk (CRC must be ≤ α) and the violation frequency `P(risk > α)` (LTT must be ≤ δ, up to
Monte-Carlo error).

### (b) Cost/accuracy trade-off
The fixed pool → test split. Baselines (`evaluation/baselines.py`):

| Baseline | Description |
|---|---|
| always-smallest / always-largest | single model |
| uncalibrated threshold | answer at stage k if its scorer's P(correct) ≥ τ, τ ∈ {0.5, 0.8} |
| empirical threshold | cheapest thresholds whose *empirical* calibration risk ≤ α, with no finite-sample correction (shows why the correction matters) |
| FrugalGPT-style | thresholds tuned on calibration data to maximize accuracy under the cost budget GuardedCascade achieves at the same target |
| random routing | each query goes straight to the smallest or the largest model at random, mixing probability set to match the cost budget |
| prompt router (RouteLLM-style) | predicts from the **prompt only** (hashed word uni/bigrams + logistic regression, fit on the scorer split) whether the small model suffices; routes straight to smallest or largest, threshold chosen on the calibration pool to meet the budget |

**Cost matching uses calibration data only.** The budget is GuardedCascade's mean cost
*on the calibration pool* at each target. Baselines choose their thresholds or mixing
probabilities on calibration-side data to meet it, and are then evaluated once on the test
split. None of the baselines carries a statistical guarantee, which is the point of the
comparison.

### (c) Distribution shift
Calibrate on task A, deploy on task B (default pairs: MMLU→GSM8K, GSM8K→MMLU,
ARC→MBPP). Compared:
- `source_calibrated_in_distribution`: the reference
- `source_calibrated_shifted`: the failure mode
- `weighted_crc`: weighted conformal risk control, with a density ratio estimated by a
  logistic domain classifier on stage-0 signals of **unlabelled** target queries. Valid
  only under *covariate shift in those features*, and only for the CRC (expected-loss)
  target.
- `recalibrated m=…`: recalibrate on `m` labelled target queries taken from the target
  pool, never from the target test split
- `monitor`: false alarm on in-distribution traffic, and detection delay (queries) once the
  traffic switches to the target task

### (d) Signal ablation
Re-runs (a)-style splits with scorers restricted to each signal set (`main.yaml →
ablation.signal_sets`) and reports cost at fixed targets. Self-consistency is charged its
sampling cost (`include_sc`).

### (e) Overhead and load
`bench_overhead.py` wraps each backend in a timer and reports `end-to-end − backend time`
percentiles: the cost of signals, scoring and routing. `locustfile.py` measures throughput
and latency of the full API under concurrent load and reports per answering stage.

## Commands

```bash
# on the GPU host, after HARDWARE_TODO.md steps H1-H6
uv run python experiments/collect.py --cascade configs/cascade.yaml \
    --tasks gsm8k mmlu arc_challenge mbpp                 # -> results/collect/<UTC>/
R=results/collect/<UTC>
uv run python experiments/run_main.py  configs/experiments/main.yaml  --records $R
uv run python experiments/run_shift.py configs/experiments/shift.yaml --records $R
uv run python experiments/export_profiles.py --records $R --out calibration/real
uv run python experiments/bench_overhead.py --cascade configs/cascade.yaml \
    --calibration-dir calibration/real --profile a0.05-d0.05
uv run python experiments/plots.py results/main/<UTC> results/shift/<UTC> results/overhead/<UTC>
uv run python paper/make_numbers.py                        # -> paper/generated/numbers.tex

# mock rehearsal of the whole pipeline (writes to scratch/, never results/)
uv run python experiments/collect.py --cascade configs/cascade.mock.collect.yaml --mock 400
```

## Reporting rules
- Plots are produced **only** from saved results, and each figure has a CSV of the plotted
  values next to it. Figures from mock data carry a "MOCK DATA - NOT A RESULT" watermark.
- Every run records its commit; a dirty working tree is flagged in `meta.json`.
- The test split is never used for tuning. Changing a config after seeing test results
  means re-running everything and saying so.
