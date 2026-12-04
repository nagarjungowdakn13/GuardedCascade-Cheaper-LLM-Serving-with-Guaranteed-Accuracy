## What and why

## Checklist
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run mypy` pass
- [ ] `uv run pytest` passes (including slow statistical tests if calibration code changed)
- [ ] Statistical changes: the guarantee is stated in the docstring and there is an empirical-coverage test
- [ ] No test-split data is used for fitting or choosing anything
- [ ] Any new number in docs or the paper comes from `results/` (raw output + `meta.json`); mock output is not presented as a result
- [ ] Docs / CHANGELOG updated
