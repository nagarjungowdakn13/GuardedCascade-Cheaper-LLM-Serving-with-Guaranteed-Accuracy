"""Deterministic mock backend for tests and CPU-only CI.

The mock is a tiny generative model of a cascade, not just a stub, so that routing and
calibration code can be tested end to end without a GPU:

* Every prompt has an intrinsic *difficulty* ``d ~ U(0, 1)``, derived from a hash of the
  prompt and shared by all mock models.
* A mock model with ``quality q`` answers correctly when ``d + noise < q``, where the noise is
  model- and sample-specific. Higher-quality models therefore tend to (but do not always)
  answer correctly whenever smaller ones do, as with real model families.
* Token log-probabilities are higher when the model is comfortably correct and lower near
  its decision boundary, so confidence signals carry real but imperfect information.

All outputs are pure functions of ``(name, quality, seed, prompt, sample index)``: identical
inputs always give identical outputs, across processes and platforms.

**Nothing produced by this backend may appear in reported results.** It exists only to
test code paths.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from guardedcascade.backends.base import Backend, BackendError
from guardedcascade.types import (
    ChatMessage,
    Completion,
    GenerationRequest,
    GenerationResult,
    HealthState,
    HealthStatus,
    Timing,
    TokenLogprob,
)

FailMode = Literal["none", "down", "timeout", "flaky"]

_MODEL_NOISE_SD = 0.12
_SAMPLE_NOISE_SD = 0.25  # multiplied by temperature


def _stable_uint64(*parts: object) -> int:
    """Platform-independent 64-bit hash (Python's ``hash`` is salted per process)."""
    h = hashlib.sha256("\x1f".join(repr(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(_stable_uint64(*parts))


def _log_sigmoid(x: float) -> float:
    # Numerically stable log(sigmoid(x)) <= 0.
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def prompt_key(messages: Sequence[ChatMessage]) -> str:
    """The text the mock keys its behaviour on: the last user message."""
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return messages[-1].content


def prompt_difficulty(key: str) -> float:
    """Intrinsic difficulty in [0, 1), shared across all mock models."""
    return float(_rng("difficulty", key).random())


def default_answer(key: str) -> str:
    """The 'ground-truth' answer the mock associates with a prompt."""
    return str(_stable_uint64("answer", key) % 1000)


class MockBackend(Backend):
    """Deterministic simulated model. See module docstring."""

    def __init__(
        self,
        name: str,
        *,
        quality: float,
        seed: int = 0,
        answer_fn: Callable[[str], str] = default_answer,
        base_latency_s: float = 0.01,
        per_token_latency_s: float = 0.001,
        simulate_latency: bool = False,
        fail_mode: FailMode = "none",
    ) -> None:
        if not 0.0 <= quality <= 1.0:
            raise ValueError(f"quality must be in [0, 1], got {quality}")
        self.name = name
        self.quality = quality
        self.seed = seed
        self.answer_fn = answer_fn
        self.base_latency_s = base_latency_s
        self.per_token_latency_s = per_token_latency_s
        self.simulate_latency = simulate_latency
        self.fail_mode: FailMode = fail_mode
        self._calls = 0

    # ----------------------------------------------------------------- simulation core

    def _margin(self, key: str, sample: int, temperature: float) -> float:
        """Positive margin means the sample is correct; magnitude drives confidence."""
        d = prompt_difficulty(key)
        model_noise = _rng("model", self.name, self.seed, key).normal(0.0, _MODEL_NOISE_SD)
        margin = self.quality - d - model_noise
        if temperature > 0 and sample > 0:
            margin -= _rng("sample", self.name, self.seed, key, sample).normal(
                0.0, _SAMPLE_NOISE_SD * temperature
            )
        return float(margin)

    def is_correct(self, key: str, sample: int = 0, temperature: float = 0.0) -> bool:
        """Ground truth for tests: would this model answer ``key`` correctly?"""
        return self._margin(key, sample, temperature) > 0

    def _answer(self, key: str, sample: int, temperature: float) -> tuple[str, float]:
        margin = self._margin(key, sample, temperature)
        truth = self.answer_fn(key)
        if margin > 0:
            return truth, margin
        # Wrong answers vary across models and samples, so disagreement is informative.
        offset = 1 + _stable_uint64("wrong", self.name, self.seed, key, sample) % 97
        try:
            wrong = str(int(truth) + offset)
        except ValueError:
            wrong = f"{truth}-alt{offset}"
        return wrong, margin

    def _token_logprobs(
        self, words: Sequence[str], margin: float, stream: tuple[object, ...], top_k: int
    ) -> tuple[TokenLogprob, ...]:
        rng = _rng("tokens", *stream)
        out: list[TokenLogprob] = []
        for i, w in enumerate(words):
            logit = 2.5 + 8.0 * margin + rng.normal(0.0, 0.8)
            lp = _log_sigmoid(logit)
            p = math.exp(lp)
            # Distribute the remaining mass geometrically over k alternatives.
            alts: list[tuple[str, float]] = [(w, lp)]
            rest = max(1.0 - p, 1e-12)
            weights = [0.5**j for j in range(1, top_k)]
            norm = sum(weights)
            for j, wgt in enumerate(weights, start=1):
                share = rest * wgt / norm
                alts.append((f"<alt{i}.{j}>", math.log(max(share, 1e-12))))
            out.append(TokenLogprob(token=w, logprob=min(lp, 0.0), top=tuple(alts[:top_k])))
        return tuple(out)

    def _check_failure(self) -> None:
        self._calls += 1
        if self.fail_mode == "down":
            raise BackendError(self.name, "backend is down (mock fail_mode=down)", retryable=True)
        if self.fail_mode == "timeout":
            raise BackendError(self.name, "request timed out (mock)", retryable=True)
        if self.fail_mode == "flaky" and self._calls % 2 == 0:
            raise BackendError(self.name, "transient failure (mock flaky)", retryable=True)

    # ------------------------------------------------------------------- Backend API

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self._check_failure()
        params = request.params
        key = prompt_key(request.messages)
        base_seed = params.seed if params.seed is not None else 0
        completions: list[Completion] = []
        total_tokens = 0
        for s in range(params.n):
            # Greedy decoding returns the same completion for every sample.
            sample = 0 if params.temperature == 0 else s + 1 + 1000 * base_seed
            answer, margin = self._answer(key, sample, params.temperature)
            text = f"Let me think step by step. The answer is {answer}."
            words = text.split(" ")
            if len(words) > params.max_tokens:
                words = words[: params.max_tokens]
                finish: Literal["stop", "length"] = "length"
            else:
                finish = "stop"
            tokens = (
                self._token_logprobs(
                    words, margin, (self.name, self.seed, key, sample), params.top_logprobs
                )
                if params.logprobs
                else ()
            )
            completions.append(
                Completion(text=" ".join(words), tokens=tokens, finish_reason=finish)
            )
            total_tokens += len(words)

        prompt_tokens = sum(len(m.content.split()) for m in request.messages)
        total_s = self.base_latency_s + self.per_token_latency_s * total_tokens
        if self.simulate_latency:
            await asyncio.sleep(total_s)
        return GenerationResult(
            model=self.name,
            completions=tuple(completions),
            prompt_tokens=prompt_tokens,
            completion_tokens=total_tokens,
            timing=Timing(ttft_s=self.base_latency_s, total_s=total_s),
        )

    async def logprobs(
        self, messages: Sequence[ChatMessage], completion: str
    ) -> tuple[TokenLogprob, ...]:
        self._check_failure()
        key = prompt_key(messages)
        truth = self.answer_fn(key)
        # A completion containing the true answer is scored as more likely the stronger
        # the model is; otherwise as less likely.
        agrees = truth in completion
        margin = self.quality - prompt_difficulty(key)
        margin = margin if agrees else -abs(margin) - 0.1
        words = completion.split(" ") if completion else []
        return self._token_logprobs(words, margin, ("score", self.name, key, completion), 0)

    async def health(self) -> HealthStatus:
        if self.fail_mode in ("down", "timeout"):
            return HealthStatus(state=HealthState.DOWN, model=self.name, detail=self.fail_mode)
        if self.fail_mode == "flaky":
            return HealthStatus(state=HealthState.DEGRADED, model=self.name, detail="flaky")
        return HealthStatus(state=HealthState.OK, model=self.name)
