"""The cascade router: per stage, answer now or escalate.

For each non-final stage ``k`` the router:

1. generates the greedy answer (plus ``k_sc`` samples if self-consistency is enabled);
2. computes difficulty signals and maps them to a score with the stage's :class:`Scorer`;
3. answers if ``score >= λ_k`` (from the active :class:`CalibrationProfile`), else escalates.

The final stage always answers.

**Graceful degradation.** If a stage's backend fails, the router escalates past it. If the
final stage fails, it returns the most confident answer produced so far, marked
``degraded=True``; that answer is *not* covered by the calibration guarantee. If no stage
produced anything, it raises :class:`CascadeUnavailableError`.

**Guarantee scope.** The statistical guarantee holds only when the scorers, sampling
settings and models are *exactly* those used to produce the calibration data. The profile
stores a fingerprint of that data, and the router checks stage names.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from guardedcascade.backends.base import Backend, BackendError
from guardedcascade.calibration.api import CalibrationProfile
from guardedcascade.energy import EnergyAccountant, NullAccountant
from guardedcascade.grading.extract import extract_number
from guardedcascade.signals.features import compute_signals
from guardedcascade.signals.scorer import Scorer
from guardedcascade.types import GenerationRequest, GenerationResult, SamplingParams

Extractor = Callable[[str], str | None]


def generic_extract(text: str) -> str | None:
    """Task-agnostic answer key for self-consistency: final number, else normalized tail."""
    num = extract_number(text)
    if num is not None:
        return num
    tail = " ".join(text.strip().lower().split()[-20:])
    return tail or None


class CascadeUnavailableError(RuntimeError):
    """No stage could produce an answer."""


@dataclass(frozen=True)
class StageRuntime:
    backend: Backend
    scorer: Scorer
    self_consistency_k: int = 0
    sample_temperature: float = 0.7

    @property
    def name(self) -> str:
        return self.backend.name


@dataclass
class StageTrace:
    stage: str
    decision: str  # "answer" | "escalate" | "error"
    score: float | None = None
    threshold: float | None = None
    latency_s: float = 0.0
    ttft_s: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    joules: float | None = None
    error: str | None = None


@dataclass
class RoutedResult:
    result: GenerationResult
    stage_index: int
    stage_name: str
    profile: str
    degraded: bool
    trace: list[StageTrace] = field(default_factory=list)
    latency_s: float = 0.0

    @property
    def joules(self) -> float | None:
        vals = [t.joules for t in self.trace if t.joules is not None]
        return sum(vals) if vals else None

    @property
    def escalations(self) -> int:
        return sum(t.decision in ("escalate", "error") for t in self.trace)


class CascadeRouter:
    def __init__(
        self,
        stages: Sequence[StageRuntime],
        profiles: Mapping[str, CalibrationProfile],
        *,
        energy: EnergyAccountant | None = None,
        extract: Extractor = generic_extract,
    ) -> None:
        if len(stages) < 1:
            raise ValueError("need at least one stage")
        names = tuple(s.name for s in stages)
        for pname, prof in profiles.items():
            if prof.stage_names != names:
                raise ValueError(
                    f"profile {pname!r} was calibrated for stages {prof.stage_names}, "
                    f"router has {names}"
                )
        self.stages = list(stages)
        self.profiles = dict(profiles)
        self.energy: EnergyAccountant = energy or NullAccountant()
        self.extract = extract

    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stages)

    def set_profile(self, profile: CalibrationProfile) -> None:
        """Install or hot-swap a profile (e.g. after recalibration)."""
        if profile.stage_names != self.stage_names:
            raise ValueError("profile stage names do not match router stages")
        self.profiles[profile.name] = profile

    def select_profile(
        self, name: str | None, alpha: float | None = None, delta: float | None = None
    ) -> CalibrationProfile | None:
        """By name, or the cheapest profile whose target is at least as strict as requested.

        Returns None if nothing qualifies, in which case the caller uses always-largest.
        """
        if name is not None:
            if name not in self.profiles:
                raise KeyError(name)
            return self.profiles[name]
        if alpha is None:
            return None
        ok = [
            p
            for p in self.profiles.values()
            if p.target.alpha <= alpha
            and (delta is None or (p.target.delta is not None and p.target.delta <= delta))
        ]
        return min(ok, key=lambda p: p.emp_cost_cert) if ok else None

    async def route(
        self, request: GenerationRequest, profile: CalibrationProfile | None
    ) -> RoutedResult:
        t_start = time.perf_counter()
        thresholds: tuple[float, ...] = (
            profile.thresholds if profile else (float("inf"),) * (len(self.stages) - 1)
        )
        pname = profile.name if profile else "always-largest"
        greedy_params = request.params.model_copy(update={"n": 1, "temperature": 0.0})
        trace: list[StageTrace] = []
        best: tuple[float, int, GenerationResult] | None = None  # (score, stage, result)
        last = len(self.stages) - 1

        for k, stage in enumerate(self.stages):
            tr = StageTrace(stage=stage.name, decision="error")
            trace.append(tr)
            t0 = time.perf_counter()
            try:
                greedy, joules = await self.energy.measure(
                    stage.name,
                    stage.backend.generate(request.model_copy(update={"params": greedy_params})),
                )
                tr.prompt_tokens, tr.completion_tokens = (
                    greedy.prompt_tokens,
                    greedy.completion_tokens,
                )
                tr.ttft_s = greedy.timing.ttft_s
                tr.joules = joules
                if k == last:
                    tr.decision = "answer"
                    tr.latency_s = time.perf_counter() - t0
                    return RoutedResult(
                        greedy, k, stage.name, pname, False, trace, time.perf_counter() - t_start
                    )
                samples = None
                if stage.self_consistency_k > 0:
                    sp = SamplingParams(
                        max_tokens=greedy_params.max_tokens,
                        temperature=stage.sample_temperature,
                        n=stage.self_consistency_k,
                        seed=request.params.seed,
                        stop=greedy_params.stop,
                        top_logprobs=0,
                        logprobs=False,
                    )
                    samples, j2 = await self.energy.measure(
                        stage.name,
                        stage.backend.generate(request.model_copy(update={"params": sp})),
                    )
                    tr.completion_tokens += samples.completion_tokens
                    tr.prompt_tokens += samples.prompt_tokens
                    if j2 is not None:
                        tr.joules = (tr.joules or 0.0) + j2
                score = stage.scorer.score_one(compute_signals(greedy, self.extract, samples))
                tr.score, tr.threshold = score, thresholds[k]
                tr.latency_s = time.perf_counter() - t0
                if best is None or score > best[0]:
                    best = (score, k, greedy)
                if score >= thresholds[k]:
                    tr.decision = "answer"
                    return RoutedResult(
                        greedy, k, stage.name, pname, False, trace, time.perf_counter() - t_start
                    )
                tr.decision = "escalate"
            except BackendError as e:
                tr.decision, tr.error = "error", str(e)
                tr.latency_s = time.perf_counter() - t0

        if best is not None:
            _, k, res = best
            return RoutedResult(
                res, k, self.stages[k].name, pname, True, trace, time.perf_counter() - t_start
            )
        raise CascadeUnavailableError("; ".join(t.error or "" for t in trace))
