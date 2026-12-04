# Contributing

Thanks for your interest! GuardedCascade is research software whose output goes into a
paper, so **correctness, reproducibility and honesty come before speed**.

## Ground rules
1. **No fabricated numbers.** Any number in docs, plots or the paper must come from a script
   in this repo, run on real hardware, with raw output under `results/` and a `meta.json`
   (commit, hardware, packages). Mock-backend output is never a result: the scripts refuse
   to write it under `results/`.
2. **Never tune on the test split.** Splits are fixed by per-example hashes
   (`data/tasks.py::assign_split`). Anything data-dependent (scorers, grids, threshold
   paths, test order, baseline budgets) uses calibration-side data only.
3. **Statistical code states its guarantee** in the docstring (what is bounded, at which
   level, under which assumption) and has an empirical-coverage test over many random
   splits (`@pytest.mark.slow`).
4. Model-generated code runs **only** through `grading.sandbox`.

## Setup
```bash
uv sync --extra experiments --extra loadtest
uv run pre-commit install          # optional: ruff + mypy on commit
```

## Before opening a PR
```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                        # strict on guardedcascade.*
uv run pytest                      # full suite incl. slow statistical tests (~3 min)
```
- Python ≥ 3.11, fully typed; line length 100; pydantic v2 frozen models across modules.
- Never use Python's salted `hash()` for anything reproducible: use sha256.
- Write result files with `newline="\n"`.
- `@pytest.mark.gpu` for tests that need real hardware (they never run in CI).
- If you change metrics, regenerate the dashboard: `uv run python deploy/grafana/build_dashboard.py`.
- If you add results, regenerate paper numbers: `uv run python paper/make_numbers.py`.
- Commit messages: imperative, optionally prefixed by area (`calibration: ...`).

## Reporting bugs
Open an issue with a minimal reproduction. For security issues see [SECURITY.md](SECURITY.md).
