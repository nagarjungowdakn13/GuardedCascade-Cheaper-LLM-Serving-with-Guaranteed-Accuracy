# PROGRESS

Last updated 2026-12-04. All work so far ran on the **home server (Windows, CPU only)**. Nothing
has run on the college server yet, because SSH to it is still unavailable (see "Blocked").

## Status by phase

| Phase | State | Notes |
|---|---|---|
| 0 Scaffold / CI / mock | done, except the hardware check | `scripts/hw_report.sh` is ready, not yet run |
| 1 Backends | client done, unverified on hardware | streaming OpenAI-compatible client for vLLM and llama.cpp; fake-transport contract tests |
| 2 Signals / data / graders | done on CPU | real dataset downloads not yet exercised; hidden-state probe deferred |
| 3 Calibration | done | CRC + LTT; guarantees verified empirically on synthetic data |
| 4 Router / API / energy / metrics | done on mock | NVML energy paths untested on a real GPU |
| 5 Experiments | code done, mock-tested | real runs need the GPU host (HARDWARE_TODO.md H8-H10) |
| 6 Hardening (Docker, Grafana, locust) | done, not built locally | image build verified only in CI (Docker disk is on C:) |
| 7 Docs / paper | done except results | README, docs/, paper skeleton with generated numbers |

## What works (verified)
- `uv run pytest`: **113 passed, 1 skipped** (the POSIX-only rlimit test is skipped on Windows), about 2 minutes.
- `ruff check`, `ruff format --check`, `mypy` (strict on `guardedcascade.*`): clean on Windows and
  `--platform linux`.
- End-to-end on the mock cascade, against a real uvicorn process over HTTP: `guardedcascade calibrate-mock` →
  `guardedcascade serve` → `/v1/chat/completions` returns OpenAI-shaped responses with
  `guardedcascade` metadata (answering stage, escalations, energy marked `simulated`, guarantee
  text). `/ready`, `/metrics` and JSON logs are working.
- **Synthetic validation of the guarantees** (`results/synthetic_guarantee/20261204T130220Z/`,
  commit 4427ed6, 200 calibration draws per setting, n=1000, true risk on 200k test points).
  *Synthetic data: this checks the statistics code, not LLM cascades.*
  - CRC: mean true risk is below α everywhere (e.g. α=0.05 → 0.0365 three-stage / 0.0385
    two-stage). Per-draw violation rates are 7.5–15%, as expected for a marginal guarantee.
  - LTT (δ=0.1): violation rate 0–1% in every setting, so conservative as expected.
  - Cost relative to always-largest: 38–75% depending on α (synthetic cost model).

## Broken / blocked / not yet verified
- **SSH:** `ssh college-server` → `Could not resolve hostname college-server`. The home server has no
  `~/.ssh/config` or keys. This needs the host, user and key (or jump host) from the user.
- **`<DEV_FOLDER_PATH>` unknown.** The remote project folder hasn't been provided.
- So there is **no hardware report, no model choice, and no real-model run of any kind**.
- The HTTP backend, NVML energy readers and remote scripts are written and unit-tested with
  fakes, but **not yet run against real vLLM/llama.cpp/NVML**.
- `logprobs()` (teacher-forced scoring) is unsupported on the HTTP backends. No default signal needs it.
- The sandbox's rlimit and `unshare --net` layers only run on Linux; they are tested in CI (Linux), not locally.
- CI is written but has never run (no GitHub remote).

## Reproduce
```bash
cd D:/GuardedCascade
U=/d/tools/uv/bin/uv
$U sync
$U run pytest                       # add -m "not slow" for the 20 s loop
$U run ruff check . && $U run ruff format --check . && $U run mypy
$U run python experiments/synthetic_guarantee.py configs/experiments/synthetic_guarantee.yaml
$U run guardedcascade calibrate-mock --n 2000          # writes calibration/mock/
GC_CALIBRATION_DIR=calibration/mock GC_DEFAULT_PROFILE=a0.1-d0.1 $U run guardedcascade serve
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"gc_risk_alpha":0.1}'
# once SSH works:
ssh college-server 'bash -s' -- "$DEV/guardedcascade" < scripts/hw_report.sh
```

## 2026-12-04 update
- Full suite passes on Linux (WSL Ubuntu, 123 tests) and Windows; ruff + mypy strict clean.
- Fixed: test-split leak in baseline cost-matching; vLLM served-model-name mismatch; docker sandbox orphaned containers.
- All hardware steps: see HARDWARE_TODO.md.

## Next steps (in order)
1. The user fixes SSH and provides the dev folder path, then run `hw_report.sh` and report the hardware.
2. Choose the model cascade from the hardware report and pin revisions (Phase 1 on hardware).
3. Collect all-stage records on the calibration/test splits, then run experiments a–e (Phase 5).
4. Phase 6: Docker/compose/Grafana/locust; Phase 7: README results + paper skeleton.
