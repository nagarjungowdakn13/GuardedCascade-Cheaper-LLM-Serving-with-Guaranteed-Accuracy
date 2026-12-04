# CLAUDE.md: project memory for GuardedCascade

Read this file, PLAN.md and PROGRESS.md at the start of every session, and keep them current.

## What this is
An LLM serving system that routes each query through a cascade of increasingly large models
and decides when to escalate using conformal risk control (CRC) or Learn-then-Test (LTT).
The operator sets a risk target ("accuracy loss vs. always-largest ≤ ε with probability
≥ 1−δ"), and the system minimizes energy (J) and latency subject to that guarantee.
Research-grade and open source, with a paper to follow: **correctness, reproducibility and
honesty over speed.**

## Hard rules (non-negotiable)
1. **No fabricated numbers.** Every number in a README, table, plot or the paper comes from a
   script in this repo, run on real hardware, with raw output under `results/` plus the
   hardware info and git commit hash. If something wasn't run, say so explicitly. Mock
   backend output is never a result.
2. **Compute host:** heavy work runs on `ssh college-server`. There, read and write ONLY inside
   `$GC_REMOTE_DIR` (= `<DEV_FOLDER_PATH>/guardedcascade`; path still unconfirmed, see
   PROGRESS.md). Never touch Dokploy, other users' files, system services or global
   packages. Use a project-local uv venv. The server is shared: cap GPU memory
   (`--gpu-memory-utilization`), never kill processes we didn't start, and run long jobs
   under tmux/nohup with logs in `logs/`.
3. **Ask the user first** before installing system packages, using root, or using more than
   half of the GPU memory.
4. **Phase discipline:** write the plan before each phase. After it, run the tests, update
   PROGRESS.md (done / works / broken / exact repro commands), commit, and summarize for
   the user.
5. **Never tune on the test split.** The calibration and test splits are fixed by seed and
   documented.
6. **Code execution (HumanEval/MBPP)** happens only in a sandboxed subprocess with timeouts,
   resource limits and no network.

## Local machine (Windows, home server): disk constraint
The C: drive is nearly full. **Everything goes on D:**
- uv binary: `D:\tools\uv\bin\uv.exe` (not on PATH; call it by full path or alias it)
- user env vars (already set): `UV_CACHE_DIR=D:\tools\uv-cache`,
  `UV_PYTHON_INSTALL_DIR=D:\tools\uv-python`, `PIP_CACHE_DIR=D:\tools\pip-cache`,
  `HF_HOME=D:\tools\hf-home`
- venv: `D:\GuardedCascade\.venv` (uses system Python 3.12, no downloaded interpreter)
- Never download model weights locally. Weights live only on the college server.

## Commands
```bash
U=/d/tools/uv/bin/uv          # in Git Bash; on Linux just `uv`
$U sync                        # install deps + dev group into .venv
$U run pytest                  # all tests (CPU, mock backend)
$U run pytest -m "not slow"    # quick loop
$U run ruff check . && $U run ruff format --check .
$U run mypy                    # strict on src/guardedcascade
bash scripts/hw_report.sh DIR  # read-only hardware inventory (run on compute host)
$U sync --extra experiments --extra loadtest   # plots/smoke/locust + full mypy
$U run guardedcascade calibrate-mock   # mock pipeline demo → calibration/mock/
GC_CALIBRATION_DIR=calibration/mock $U run guardedcascade serve
```

## Architecture (current + planned)
```
src/guardedcascade/
  types.py          ChatMessage, SamplingParams, GenerationRequest/Result, TokenLogprob, Health
  config.py         CascadeConfig/StageConfig (YAML, pinned revisions), ServerSettings (GC_* env)
  backends/
    base.py         Backend ABC: generate / logprobs / health; BackendError(retryable)
    mock.py         deterministic simulated model (difficulty × quality), fault injection
    openai_http.py  streaming client for vLLM / llama.cpp OpenAI-compatible servers
  signals/          features.py (logprob stats, top-k entropy, self-consistency), scorer.py
  grading/          extract.py (numeric / choice / code), sandbox.py (code execution)
  data/tasks.py     Example schema, prompts, row converters, hash splits, grade()
  calibration/      cascade.py (data + vectorized eval), crc.py, ltt.py, pvalues.py, fwer.py,
                    grid.py (grids/paths/Pareto), api.py (calibrate → CalibrationProfile),
                    synthetic.py (test-only generator)
  collect.py        run all stages per labelled example → ExampleRecord → CascadeData
  router.py         CascadeRouter: per-stage answer/escalate, degradation, profile selection
  energy/           meters.py (NVML counter, power sampling, EnergyLedger), accountants
  api/              app.py (FastAPI), schemas, metrics (Prometheus), logs (JSON), service (wiring)
  monitoring.py     ShiftMonitor (escalation drift, realized-loss LCB), recalibrate()
  provenance.py     git commit + hardware + package versions saved next to results
  calibration/weighted.py  weighted CRC + density-ratio estimation (covariate shift)
  evaluation/       records, data roles, baselines, experiment protocols, mock tasks, io guard
  cli.py            guardedcascade serve | calibrate-mock
experiments/        collect, run_main (a,b,d), run_shift (c), bench_overhead (e1),
                    export_profiles, plots; raw results → results/<exp>/<UTC>/ (mock refused)
loadtest/           locust (e2)        deploy/   Prometheus, alerts, Grafana dashboard
paper/              main.tex + make_numbers.py → paper/generated/ (never type numbers)
HARDWARE_TODO.md    runbook for every step that needs the GPU host
```

## Conventions
- Python ≥ 3.11, fully typed; mypy strict on `guardedcascade.*`; ruff (line length 100).
- Pydantic v2 frozen models for data crossing module boundaries.
- Backends are async. Never use Python's salted `hash()` for anything reproducible: use
  sha256 (see `backends/mock.py::_stable_uint64`).
- Statistical code: every guarantee is stated in the docstring (what is bounded, at what
  level, under which assumption) and has an empirical-coverage test over many random splits.
- Tests: pytest + hypothesis; `@pytest.mark.slow` for long statistical tests and
  `@pytest.mark.gpu` for anything needing real hardware (never in CI).
- Commit messages: imperative, prefixed by phase, e.g. `phase0: scaffold repo`.
- Write result files with `newline="
"` (Windows would otherwise emit CRLF).
- Anything data-dependent in calibration (grids, paths, Pareto order, scorer fitting) must use
  data disjoint from the certification split. `calibrate()` enforces this for grids/paths/order;
  scorers are the caller's responsibility (see `cli.calibrate_mock`).
- Mock energy is `energy_source="simulated"`; config validation forbids it for real backends.
- Baselines are cost-matched and tuned on calibration-side data only (regression-tested).
- vLLM must serve under the HF model id the client sends (`--served-model-name <model_id> <stage>`).
- Linux tests locally: WSL Ubuntu via `scratch/wsl_test.sh` (uv in D:\tools\uv-linux, venv
  `.venv-linux`, cache D:\tools\uv-cache-linux); run with `MSYS_NO_PATHCONV=1`.
- Never build Docker images locally (Docker/WSL disk is on C:); CI builds them.
- Python edits through bash heredocs mangle backslash escapes; use the Edit tool.
