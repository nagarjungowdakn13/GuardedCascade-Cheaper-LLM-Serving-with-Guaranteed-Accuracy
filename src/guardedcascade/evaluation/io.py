"""Output-directory handling for experiment scripts, with a guard against mock results.

Every run writes to ``<base>/<experiment>/<UTC timestamp>/`` together with ``meta.json``
(git commit, hardware, packages, config). Runs on mock data must go to ``scratch/``. Writing
them under ``results/`` is refused, so mock numbers can never be mistaken for results.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from guardedcascade import provenance

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"
SCRATCH_DIR = REPO_ROOT / "scratch"


class MockResultsError(RuntimeError):
    pass


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


def run_dir(base: Path | None, experiment: str, *, mock: bool, config: dict[str, Any]) -> Path:
    root = (base or (SCRATCH_DIR if mock else RESULTS_DIR)).resolve()
    if mock and (root == RESULTS_DIR.resolve() or RESULTS_DIR.resolve() in root.parents):
        raise MockResultsError("refusing to write mock-backend output under results/")
    out = root / experiment / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    provenance.write(out / "meta.json", {**config, "mock": mock})
    return out
