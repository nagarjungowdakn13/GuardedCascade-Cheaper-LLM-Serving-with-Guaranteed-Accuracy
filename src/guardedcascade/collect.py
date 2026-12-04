"""Offline data collection: run *every* stage on every labelled example.

The output is the raw material for calibration, scorer training and all experiments. Each
record holds, per stage, the greedy answer's correctness, its difficulty signals, tokens,
latency and energy. Self-consistency samples are generated and their cost recorded
separately, so ablations can include or exclude them honestly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from guardedcascade.backends.base import BackendError
from guardedcascade.calibration.cascade import CascadeData, vs_largest_loss
from guardedcascade.energy import EnergyAccountant, NullAccountant
from guardedcascade.router import StageRuntime
from guardedcascade.signals.features import compute_signals
from guardedcascade.signals.scorer import Scorer
from guardedcascade.types import ChatMessage, GenerationRequest, SamplingParams


class StageRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage: str
    text: str
    correct: bool
    signals: dict[str, float]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    ttft_s: float | None
    joules: float | None
    sc_tokens: int = 0
    sc_latency_s: float = 0.0
    sc_joules: float | None = None
    error: str | None = None


class ExampleRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    uid: str
    split: str
    stages: tuple[StageRecord, ...]
    task: str = ""
    prompt: str = ""  # last user message; used only by the prompt-only router baseline


async def collect_example(
    uid: str,
    split: str,
    messages: Sequence[ChatMessage],
    stages: Sequence[StageRuntime],
    *,
    grade: Callable[[str], bool],
    extract: Callable[[str], str | None],
    energy: EnergyAccountant | None = None,
    max_tokens: int = 512,
    seed: int = 0,
    task: str = "",
) -> ExampleRecord:
    acc = energy or NullAccountant()
    msgs = tuple(messages)
    out: list[StageRecord] = []
    for st in stages:
        greedy_req = GenerationRequest(
            messages=msgs, params=SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=seed)
        )
        t0 = time.perf_counter()
        try:
            g, j = await acc.measure(st.name, st.backend.generate(greedy_req))
        except BackendError as e:
            out.append(
                StageRecord(
                    stage=st.name, text="", correct=False, signals={}, prompt_tokens=0,
                    completion_tokens=0, latency_s=time.perf_counter() - t0, ttft_s=None,
                    joules=None, error=str(e),
                )
            )  # fmt: skip
            continue
        latency = time.perf_counter() - t0
        samples, sc_j, sc_lat, sc_tok = None, None, 0.0, 0
        if st.self_consistency_k > 0:
            sreq = GenerationRequest(
                messages=msgs,
                params=SamplingParams(
                    max_tokens=max_tokens,
                    temperature=st.sample_temperature,
                    n=st.self_consistency_k,
                    seed=seed,
                    logprobs=False,
                    top_logprobs=0,
                ),
            )
            t1 = time.perf_counter()
            samples, sc_j = await acc.measure(st.name, st.backend.generate(sreq))
            sc_lat = time.perf_counter() - t1
            sc_tok = samples.prompt_tokens + samples.completion_tokens
        out.append(
            StageRecord(
                stage=st.name,
                text=g.text,
                correct=grade(g.text),
                signals=compute_signals(g, extract, samples),
                prompt_tokens=g.prompt_tokens,
                completion_tokens=g.completion_tokens,
                latency_s=latency,
                ttft_s=g.timing.ttft_s,
                joules=j,
                sc_tokens=sc_tok,
                sc_latency_s=sc_lat,
                sc_joules=sc_j,
            )
        )
    prompt = next((m.content for m in reversed(msgs) if m.role == "user"), "")
    return ExampleRecord(uid=uid, split=split, stages=tuple(out), task=task, prompt=prompt)


def to_cascade_data(
    records: Sequence[ExampleRecord],
    scorers: Mapping[str, Scorer],
    *,
    cost: str = "joules",
    include_sc_cost: bool = True,
) -> CascadeData:
    """Build calibration arrays. Records with any stage error are dropped (and counted).

    Args:
        cost: "joules" (requires energy measurements), "latency" or "tokens".
        include_sc_cost: add self-consistency sampling cost to each non-final stage.
    """
    good = [r for r in records if all(s.error is None for s in r.stages)]
    if not good:
        raise ValueError("no complete records")
    names = [s.stage for s in good[0].stages]
    k = len(names)
    correct = np.array([[s.correct for s in r.stages] for r in good], dtype=bool)
    scores = np.column_stack(
        [scorers[names[j]].score([r.stages[j].signals for r in good]) for j in range(k - 1)]
    ) if k > 1 else np.zeros((len(good), 0))  # fmt: skip

    def stage_cost(s: StageRecord, is_last: bool) -> float:
        extra = 0.0
        if cost == "joules":
            if s.joules is None:
                raise ValueError("energy not recorded; use cost='latency' or 'tokens'")
            base = s.joules
            extra = s.sc_joules or 0.0
        elif cost == "latency":
            base, extra = s.latency_s, s.sc_latency_s
        elif cost == "tokens":
            base, extra = float(s.prompt_tokens + s.completion_tokens), float(s.sc_tokens)
        else:
            raise ValueError(f"unknown cost {cost!r}")
        return base + (extra if include_sc_cost and not is_last else 0.0)

    costs = np.array([[stage_cost(s, j == k - 1) for j, s in enumerate(r.stages)] for r in good])
    return CascadeData.from_arrays(scores, vs_largest_loss(correct), costs)


def summarize_records(records: Sequence[ExampleRecord]) -> dict[str, Any]:
    good = [r for r in records if all(s.error is None for s in r.stages)]
    names = [s.stage for s in records[0].stages] if records else []
    acc = {
        n: float(np.mean([r.stages[j].correct for r in good])) if good else None
        for j, n in enumerate(names)
    }
    return {"n": len(records), "complete": len(good), "accuracy": acc}
