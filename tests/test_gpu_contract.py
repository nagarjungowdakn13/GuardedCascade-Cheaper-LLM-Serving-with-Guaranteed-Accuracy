"""Contract tests against REAL model servers (vLLM / llama.cpp) and a real GPU.

Never run in CI. On the GPU host, after launching the servers (HARDWARE_TODO.md, H6):

    GC_TEST_CASCADE=configs/cascade.yaml uv run pytest -m gpu -v tests/test_gpu_contract.py

Each check is something the calibration guarantee or the energy accounting relies on.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from guardedcascade.backends import build_backend
from guardedcascade.config import CascadeConfig, StageConfig
from guardedcascade.types import ChatMessage, GenerationRequest, HealthState, SamplingParams

pytestmark = pytest.mark.gpu

CASCADE = os.environ.get("GC_TEST_CASCADE")
if not CASCADE:
    pytest.skip("set GC_TEST_CASCADE=<real cascade yaml>", allow_module_level=True)

CFG = CascadeConfig.from_yaml(Path(CASCADE))
STAGES = [s for s in CFG.stages if s.backend != "mock"]
PROMPT = (ChatMessage(role="user", content="What is 17 + 25? Answer with just the number."),)


def request(**params: object) -> GenerationRequest:
    return GenerationRequest(messages=PROMPT, params=SamplingParams(max_tokens=32, **params))


@pytest.fixture(params=STAGES, ids=[s.name for s in STAGES])
def stage(request: pytest.FixtureRequest) -> StageConfig:
    s: StageConfig = request.param
    return s


async def test_health_ok_and_model_served(stage: StageConfig) -> None:
    b = build_backend(stage)
    try:
        h = await b.health()
        assert h.state == HealthState.OK, h.detail
    finally:
        await b.aclose()


async def test_greedy_is_deterministic_with_logprobs(stage: StageConfig) -> None:
    """Calibration data must be reproducible: same prompt + seed -> same greedy answer."""
    b = build_backend(stage)
    try:
        r1 = await b.generate(request(seed=0))
        r2 = await b.generate(request(seed=0))
        assert r1.text == r2.text
        toks = r1.completions[0].tokens
        assert toks, "no token logprobs returned (signals need them)"
        assert all(t.logprob <= 0 for t in toks)
        assert any(len(t.top) >= 2 for t in toks), "top-k logprobs missing (entropy signal)"
        assert r1.timing.ttft_s is not None
        assert 0 < r1.timing.ttft_s <= r1.timing.total_s
        assert r1.completion_tokens > 0
    finally:
        await b.aclose()


async def test_self_consistency_samples(stage: StageConfig) -> None:
    if stage.self_consistency_k == 0:
        pytest.skip("stage has no self-consistency samples")
    b = build_backend(stage)
    try:
        r = await b.generate(request(temperature=stage.sample_temperature, n=3, seed=1))
        assert len(r.completions) == 3
    finally:
        await b.aclose()


async def test_nvml_energy_counter_increases() -> None:
    if CFG.energy != "nvml":
        pytest.skip("cascade does not use NVML energy")
    from guardedcascade.energy.meters import best_reader  # noqa: PLC0415

    reader = best_reader()
    assert reader is not None, "no NVML reader: install the gpu extra / check the driver"
    print(f"energy source: {reader.source}")
    start = getattr(reader, "start", None)
    if callable(start):
        start()
    b = build_backend(STAGES[-1])
    try:
        e0 = reader.read_joules()
        t0 = time.perf_counter()
        for _ in range(3):
            await b.generate(request(seed=0))
        e1 = reader.read_joules()
        dt = time.perf_counter() - t0
    finally:
        await b.aclose()
        stop = getattr(reader, "stop", None)
        if callable(stop):
            stop()
    assert e1 > e0, "energy counter did not advance during generation"
    print(f"{e1 - e0:.1f} J over {dt:.2f} s (mean {(e1 - e0) / dt:.0f} W)")
