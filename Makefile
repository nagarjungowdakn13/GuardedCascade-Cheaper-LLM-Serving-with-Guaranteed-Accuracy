# Convenience targets (Linux/macOS/Git Bash). Everything is also runnable with plain `uv run`.
UV ?= uv
.PHONY: install test test-quick lint typecheck check mock-serve dashboard paper smoke

install:      ; $(UV) sync --extra experiments --extra loadtest
test:         ; $(UV) run pytest -m "not gpu"
test-quick:   ; $(UV) run pytest -m "not slow and not gpu"
lint:         ; $(UV) run ruff check . && $(UV) run ruff format --check .
typecheck:    ; $(UV) run mypy
check: lint typecheck test
mock-serve:
	$(UV) run guardedcascade calibrate-mock
	GC_CALIBRATION_DIR=calibration/mock GC_DEFAULT_PROFILE=a0.1-d0.1 $(UV) run guardedcascade serve
dashboard:    ; $(UV) run python deploy/grafana/build_dashboard.py
paper:        ; $(UV) run python paper/make_numbers.py
smoke:        ; $(UV) run pytest tests/test_experiments_smoke.py -v
