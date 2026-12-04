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
- [ ] vLLM backend (OpenAI-compatible HTTP client, logprobs, retries, timeouts)
- [ ] llama.cpp server backend
- [ ] Contract tests run against mock HTTP transports (CPU) and real servers (`@gpu`)
- [ ] Remote setup script: uv venv inside `$GC_REMOTE_DIR`, HF cache inside it, tmux launch
      of vLLM with `--gpu-memory-utilization ≤ 0.5` (ask before exceeding)
- [ ] Choose cascade models from the hardware report; pin HF revisions in `configs/`
- [ ] Single-model end-to-end smoke test on real hardware; raw output saved

## Phase 2: difficulty signals, data loaders, graders
- [ ] Signals: mean/min token logprob, predictive entropy (top-k), self-consistency over k
      samples (cost accounted), optional hidden-state probe (fit on calibration split only)
- [ ] Loaders with fixed seeded calibration/test splits: GSM8K, MMLU (documented subset),
      ARC-Challenge, MBPP (and/or HumanEval)
- [ ] Graders: numeric extraction (GSM8K), letter choice (MMLU/ARC), sandboxed code execution
      (subprocess, timeout, rlimits, no network)

## Phase 3: calibration (the heart)
- [ ] Losses: cascade-vs-largest 0/1 loss; general bounded loss in [0, B]
- [ ] Conformal Risk Control (expected-loss guarantee, monotone loss in λ)
- [ ] Learn-then-Test: Hoeffding, binomial (exact), Hoeffding–Bentkus p-values;
      Bonferroni and fixed-sequence testing (high-probability guarantee)
- [ ] Joint multi-stage threshold calibration choosing the min-energy valid configuration
- [ ] Synthetic-data empirical-guarantee tests over many random splits
- [ ] docs/guarantees.md: statement, assumptions (exchangeability), what each mode gives

## Phase 4: cascade router, API, energy accounting, metrics
- [ ] Router (per-stage answer vs escalate), graceful degradation on backend failure
- [ ] Energy: NVML total-energy counter (fallback: power sampling), token-share attribution
      under batching (documented); TTFT, end-to-end latency, tokens
- [ ] FastAPI OpenAI-compatible `/v1/chat/completions`, risk profile per request, response
      metadata (answering stage, joules), validation, timeouts, JSON logs
- [ ] Prometheus metrics; shift monitor (escalation rate, realized loss) + alerting
- [ ] Mitigation: periodic and/or weighted conformal recalibration

## Phase 5: experiments (all raw results saved, plots from saved results only)
- [ ] (a) empirical loss vs target over many random splits
- [ ] (b) energy & latency vs target vs baselines (always-largest/smallest, uncalibrated
      threshold, random at matched cost, FrugalGPT-style, RouteLLM-style if feasible)
- [ ] (c) distribution shift: cross-dataset calibration, failure + mitigation
- [ ] (d) signal ablation
- [ ] (e) router overhead + throughput under load (locust)

## Phase 6: production hardening
- [ ] Dockerfile(s), docker-compose with Prometheus + Grafana dashboard JSON
- [ ] Load tests, failure-injection tests, sandbox security review

## Phase 7: documentation & paper
- [ ] README (motivation, Mermaid architecture, quickstart, results linked to raw data, limitations)
- [ ] docs/ on the math of the guarantees
- [ ] paper/ LaTeX skeleton whose numbers are generated from results files
