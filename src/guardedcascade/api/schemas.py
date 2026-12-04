"""OpenAI-compatible request/response schemas, plus GuardedCascade metadata."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from guardedcascade.types import Role


class InMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Role
    content: str = Field(max_length=200_000)


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat API; unknown fields are ignored for client compatibility."""

    model_config = ConfigDict(extra="ignore")

    model: str = "guardedcascade"
    messages: list[InMessage] = Field(min_length=1, max_length=256)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    n: int = Field(default=1, ge=1, le=1)
    # GuardedCascade extensions (headers X-GC-Profile / X-GC-Risk-Alpha / X-GC-Risk-Delta
    # are equivalent; the body wins if both are given).
    gc_profile: str | None = None
    gc_risk_alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    gc_risk_delta: float | None = Field(default=None, gt=0.0, lt=1.0)


class StageTraceOut(BaseModel):
    stage: str
    decision: str
    score: float | None
    threshold: float | None
    latency_s: float
    ttft_s: float | None
    prompt_tokens: int
    completion_tokens: int
    joules: float | None
    error: str | None


class GCMetadata(BaseModel):
    model_config = ConfigDict(ser_json_inf_nan="strings")

    answered_by: str
    stage_index: int
    profile: str
    guarantee: str | None
    degraded: bool
    escalations: int
    energy_joules: float | None
    energy_source: str
    latency_s: float
    trace: list[StageTraceOut]


class Choice(BaseModel):
    index: int = 0
    message: dict[str, str]
    finish_reason: Literal["stop", "length", "error"]
    logprobs: Any = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(ser_json_inf_nan="strings")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    guardedcascade: GCMetadata
