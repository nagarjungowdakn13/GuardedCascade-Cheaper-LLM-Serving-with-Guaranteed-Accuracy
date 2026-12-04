"""Core data types shared by backends, signals, the router and the API.

These are deliberately plain, immutable pydantic models so they serialize cleanly into
results files and API responses.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChatMessage(_Frozen):
    role: Role
    content: str


class SamplingParams(_Frozen):
    """Decoding parameters. ``temperature == 0`` means greedy decoding."""

    max_tokens: int = Field(default=512, ge=1, le=32_768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stop: tuple[str, ...] = ()
    n: int = Field(default=1, ge=1, le=64, description="Number of independent samples.")
    logprobs: bool = True
    top_logprobs: int = Field(default=5, ge=0, le=20)


class GenerationRequest(_Frozen):
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    params: SamplingParams = SamplingParams()
    request_id: str | None = None


class TokenLogprob(_Frozen):
    """Log-probability of one generated token, plus the top alternatives at that position."""

    token: str
    logprob: float = Field(le=0.0)
    top: tuple[tuple[str, float], ...] = ()


class Completion(_Frozen):
    """One sampled completion."""

    text: str
    tokens: tuple[TokenLogprob, ...] = ()
    finish_reason: Literal["stop", "length", "error"] = "stop"

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)


class Timing(_Frozen):
    """Wall-clock timings measured by the backend client, in seconds."""

    ttft_s: float | None = Field(default=None, ge=0.0, description="Time to first token.")
    total_s: float = Field(ge=0.0)


class GenerationResult(_Frozen):
    model: str
    completions: tuple[Completion, ...] = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    timing: Timing

    @property
    def text(self) -> str:
        """Text of the first completion (the one used as the answer)."""
        return self.completions[0].text


class HealthState(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    DOWN = "down"


class HealthStatus(_Frozen):
    state: HealthState
    model: str
    detail: str = ""
