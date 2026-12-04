# PLAN

Legend: `[x]` done and verified · `[~]` partially done / done but not verified on real hardware · `[ ]` not started.
Every phase ends with: tests passing → PROGRESS.md updated → commit → summary to the user.

## Phase 0: hardware check, scaffold, project memory, CI, mock backend
- [ ] **Hardware check of college-server** (BLOCKED: `ssh college-server` doesn't resolve from
      the home server; `<DEV_FOLDER_PATH>` not provided). Script ready: `scripts/hw_report.sh`.
- [x] Repo scaffold (uv, src layout, ruff, mypy strict, pytest+hypothesis), Apache-2.0
- [x] CLAUDE.md, PLAN.md, PROGRESS.md
- [x] GitHub Actions CI: lint, format check, mypy, unit tests on CPU (py3.11 + 3.12)
- [x] Core types + config (YAML cascade, pinned revisions enforced for real backends)
- [x] Backend ABC (generate / logprobs / health) + deterministic mock backend with
      difficulty × quality model and fault injection; tests incl. property tests

## Phase 1: backend layer + single-model serving end to end on the college server
- [~] vLLM backend (OpenAI-compatible streaming client, logprobs, TTFT, retries, timeouts): fake-transport tests pass; untested on a real server
- [~] llama.cpp server backend (same client, per-sample requests): untested on a real server
- [~] Contract tests against fake HTTP transports (done); against real servers (`@gpu`): pending
- [~] Remote scripts written (`scripts/remote/`: env confinement, setup, tmux vLLM launch capped at
      0.45 GPU memory, refuses >0.5 without opt-in). Not run yet (no SSH)
- [ ] Choose cascade models from the hardware report; pin HF revisions in `configs/`
- [ ] Single-model end-to-end smoke test on real hardware; raw output saved

## Phase 2: difficulty signals, data loaders, graders
- [x] Signals: mean/min token logprob, top-k predictive entropy, self-consistency (cost accounted),
      logistic Scorer fit on non-certification data
- [ ] Optional hidden-state probe (needs offline HF forward passes; deferred)
- [~] Converters + hash-based stable splits + pinned dataset revisions (configs/datasets.yaml);
      offline-tested on fixture rows; real downloads not yet exercised
- [x] Graders: numeric (GSM8K), letter choice (MMLU/ARC), sandboxed code execution (MBPP/HumanEval)
      (rlimit + unshare paths only exercised on Linux CI, not on Windows dev box)

## Phase 3: calibration (the heart)
- [x] Losses: cascade-vs-largest 0/1 loss; general bounded loss in [0, B]
- [x] Conformal Risk Control along monotone paths with per-sample monotonization
- [x] Learn-then-Test: Hoeffding, binomial, Hoeffding–Bentkus; Bonferroni + fixed-sequence
- [x] Joint multi-stage calibration choosing the min-cost valid configuration (disjoint selection split)
- [x] Synthetic-data empirical-guarantee tests over many random splits (+ negative control)
- [x] docs/guarantees.md

## Phase 4: cascade router, API, energy accounting, metrics
- [x] Router (per-stage answer vs escalate), graceful degradation on backend failure
- [~] Energy: NVML counter / power-sampling readers + token-share ledger (unit-tested with fake
      readers; NVML paths untested on real GPU); TTFT, latency, tokens recorded
- [x] FastAPI OpenAI-compatible `/v1/chat/completions`, risk profile per request, metadata,
      validation, size limit, timeouts, JSON logs (verified live on mock)
- [x] Prometheus metrics; shift monitor (escalation drift, realized-loss LCB) + alert gauges
- [~] Mitigation: `recalibrate()` + hot-swap implemented; weighted conformal and evaluation in Phase 5

## Phase 5: experiments (all raw results saved, plots from saved results only)
Code done and smoke-tested on mock (`tests/test_experiments_smoke.py`); real runs need the
GPU host: see HARDWARE_TODO.md H8-H10.
- [~] (a) empirical loss vs target over many random splits (`run_main.py`)
- [~] (b) energy & latency vs target vs baselines: always-largest/smallest, uncalibrated
      threshold, empirical threshold, FrugalGPT-style, random at matched cost, RouteLLM-style
      prompt router; cost-matched on calibration data only
- [~] (c) distribution shift: cross-task calibration, weighted CRC, recalibration, monitor delay
- [~] (d) signal ablation
- [~] (e) router overhead (`bench_overhead.py`) + throughput under load (`loadtest/`)
- [x] synthetic validation of the guarantees (`results/synthetic_guarantee/`)

## Phase 6: production hardening
- [~] Dockerfile, docker-compose (Prometheus + Grafana + alerts, optional vLLM GPU profile):
      compose validated; image build verified only in CI (local Docker disk is on C:)
- [x] Load test (locust, verified against live mock), failure injection (mock faults)
- [x] Sandbox: process backend + docker backend; threat model in docs/security.md
- [x] Optional bearer-token auth; deploy files kept consistent with code by tests

## Phase 7: documentation & paper
- [x] README (motivation, Mermaid architecture, quickstart, synthetic results linked to raw data, limitations)
- [x] docs/: guarantees, architecture, experiments, security
- [x] paper/ LaTeX skeleton; numbers generated by `paper/make_numbers.py` ([not run] when missing)
- [x] GitHub readiness: CONTRIBUTING, SECURITY, CoC, CITATION, CHANGELOG, templates, dependabot, CI
- [ ] Real results in README and paper (after HARDWARE_TODO.md)
