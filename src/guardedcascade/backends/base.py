"""Abstract backend interface.

Every inference engine (vLLM, llama.cpp server, the deterministic mock) implements
:class:`Backend`. The router and the API only ever talk to this interface, so the cascade
is engine-agnostic and any stage can be swapped for any backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from guardedcascade.types import (
    ChatMessage,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    TokenLogprob,
)


class BackendError(RuntimeError):
    """Raised when a backend cannot serve a request (down, timeout, malformed response)."""

    def __init__(self, model: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(f"[{model}] {message}")
        self.model = model
        self.retryable = retryable


class Backend(ABC):
    """A single model served by some inference engine."""

    #: Stable name of this cascade stage (e.g. ``"qwen-0.5b"``). Used in metrics and results.
    name: str

    @abstractmethod
    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate ``request.params.n`` completions, with per-token logprobs if requested.

        Raises:
            BackendError: if the backend is unavailable or returns an invalid response.
        """

    @abstractmethod
    async def logprobs(
        self, messages: Sequence[ChatMessage], completion: str
    ) -> tuple[TokenLogprob, ...]:
        """Score a *fixed* completion under this model (teacher forcing).

        Returns the log-probability of each completion token given the chat prompt and the
        preceding completion tokens.
        """

    @abstractmethod
    async def health(self) -> HealthStatus:
        """Cheap liveness/readiness check. Must not raise."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook, intentionally empty
        """Release resources (HTTP clients, etc.)."""
