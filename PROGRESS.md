# PROGRESS

## Phase 0 (2026-12-04): scaffold done, hardware check BLOCKED

### Done
- Repo scaffold: uv project (src layout), Apache-2.0, ruff, mypy (strict on core), pytest +
  hypothesis + pytest-asyncio, GitHub Actions CI (py3.11/3.12; lint, format, mypy, tests).
- `guardedcascade.types`: frozen pydantic models for requests, results, token logprobs, health.
- `guardedcascade.config`: YAML cascade config. Real backends must pin `revision` and set
  `base_url`. `ServerSettings` comes from `GC_*` env vars.
- `guardedcascade.backends`: `Backend` ABC (`generate`, `logprobs`, `health`, `aclose`),
  `BackendError(retryable)`, and the deterministic `MockBackend`:
  - shared per-prompt difficulty `d ~ U(0,1)` (sha256-derived, platform-independent);
    model correct iff `quality − d − noise > 0`;
  - logprobs correlate with correctness (tested: AUROC > 0.75 at quality 0.5);
  - temperature sampling gives disagreement (for self-consistency); fault injection
    (`down`, `timeout`, `flaky`).
- `scripts/hw_report.sh`: read-only inventory (GPU/driver/CUDA, GPU processes, NVML
  total-energy probe, CPU/RAM/disk, RAPL readability, tooling). Syntax-checked; **not yet run
  on the college server.**
- Local disk: C: has about 6 GB free, so uv, its caches, the HF cache and the venv all live on D:
  (see CLAUDE.md).

### Works (verified)
- `uv run pytest`: 17 passed · `uv run ruff check .`: clean · `uv run mypy`: clean.
- CI workflow is written but has **not run yet** (no GitHub remote configured).

### Broken / blocked
- **`ssh college-server` fails:** `Could not resolve hostname college-server`. The home
  server has no `~/.ssh/config` or keys. This needs the host, user and key (or jump host)
  from the user.
- **`<DEV_FOLDER_PATH>` unknown:** the remote working directory hasn't been provided.
- So no hardware report exists yet and **no models have been chosen.**

### Reproduce
```bash
cd D:/GuardedCascade
/d/tools/uv/bin/uv sync
/d/tools/uv/bin/uv run pytest
/d/tools/uv/bin/uv run ruff check . && /d/tools/uv/bin/uv run ruff format --check .
/d/tools/uv/bin/uv run mypy
# once SSH works (DEV = remote dev folder):
ssh college-server 'bash -s' -- "$DEV/guardedcascade" < scripts/hw_report.sh
```
