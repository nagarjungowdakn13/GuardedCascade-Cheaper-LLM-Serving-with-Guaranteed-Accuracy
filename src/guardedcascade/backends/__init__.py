"""Inference backends behind a common :class:`Backend` interface."""

from __future__ import annotations

from guardedcascade.backends.base import Backend, BackendError
from guardedcascade.backends.mock import MockBackend
from guardedcascade.backends.openai_http import OpenAIHTTPBackend
from guardedcascade.config import StageConfig

__all__ = ["Backend", "BackendError", "MockBackend", "OpenAIHTTPBackend", "build_backend"]


def build_backend(stage: StageConfig) -> Backend:
    """Instantiate the backend for one cascade stage."""
    if stage.backend == "mock":
        opts = dict(stage.options)
        quality = float(opts.pop("quality", 0.5))
        opts.pop("joules_per_token", None)  # consumed by the simulated energy accountant
        return MockBackend(stage.name, quality=quality, **opts)
    assert stage.base_url is not None  # enforced by StageConfig validation
    return OpenAIHTTPBackend(
        stage.name,
        base_url=str(stage.base_url),
        model_id=str(stage.options.get("served_model_name", stage.model_id)),
        flavor=stage.backend,
        timeout_s=stage.timeout_s,
        max_retries=stage.max_retries,
        api_key=stage.options.get("api_key"),
    )
