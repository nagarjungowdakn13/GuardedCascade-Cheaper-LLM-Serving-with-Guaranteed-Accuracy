"""Inference backends behind a common :class:`Backend` interface."""

from __future__ import annotations

from guardedcascade.backends.base import Backend, BackendError
from guardedcascade.backends.mock import MockBackend
from guardedcascade.config import StageConfig

__all__ = ["Backend", "BackendError", "MockBackend", "build_backend"]


def build_backend(stage: StageConfig) -> Backend:
    """Instantiate the backend for one cascade stage."""
    if stage.backend == "mock":
        opts = dict(stage.options)
        quality = float(opts.pop("quality", 0.5))
        return MockBackend(stage.name, quality=quality, **opts)
    # vLLM and llama.cpp HTTP clients land in Phase 1.
    raise NotImplementedError(f"backend {stage.backend!r} is implemented in Phase 1")
