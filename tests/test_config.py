from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from guardedcascade.backends import MockBackend, build_backend
from guardedcascade.config import CascadeConfig, StageConfig

REPO = Path(__file__).resolve().parents[1]


def test_mock_cascade_yaml_loads_and_builds() -> None:
    cfg = CascadeConfig.from_yaml(REPO / "configs" / "cascade.mock.yaml")
    assert len(cfg.stages) == 3
    backends = [build_backend(s) for s in cfg.stages]
    assert all(isinstance(b, MockBackend) for b in backends)
    qualities = [b.quality for b in backends if isinstance(b, MockBackend)]
    assert qualities == sorted(qualities)


def test_real_backend_requires_revision_and_url() -> None:
    with pytest.raises(ValidationError, match="revision"):
        StageConfig(name="a", backend="vllm", model_id="x", base_url="http://h:1")
    with pytest.raises(ValidationError, match="base_url"):
        StageConfig(
            name="a",
            backend="vllm",
            model_id="x",
            revision="0123456789abcdef0123456789abcdef01234567",
        )


def test_unique_stage_names() -> None:
    s = StageConfig(name="a", backend="mock", model_id="m")
    with pytest.raises(ValidationError, match="unique"):
        CascadeConfig(stages=(s, s))


def test_stage_name_pattern() -> None:
    with pytest.raises(ValidationError):
        StageConfig(name="Bad Name", backend="mock", model_id="m")
