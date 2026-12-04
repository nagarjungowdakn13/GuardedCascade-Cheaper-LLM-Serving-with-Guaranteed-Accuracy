"""Experiment (e1): serving overhead of the router itself.

    uv run python experiments/bench_overhead.py --cascade configs/cascade.yaml \
        --calibration-dir calibration/<name> --profile <profile> --n 500

Every backend is wrapped in a timer, so overhead = route() wall time − time inside backend
calls. That covers signal computation, scoring, threshold logic, energy bookkeeping and
asyncio scheduling. With the mock cascade the backend time is ~0, which isolates pure router
cost (written to scratch/). With real backends, the overhead is also reported relative to
end-to-end latency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from guardedcascade.api.service import build_router
from guardedcascade.backends.base import Backend
from guardedcascade.config import CascadeConfig
from guardedcascade.evaluation.io import run_dir
from guardedcascade.evaluation.records import dump_json
from guardedcascade.router import StageRuntime
from guardedcascade.types import (
    ChatMessage,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    SamplingParams,
    TokenLogprob,
)


class TimedBackend(Backend):
    def __init__(self, inner: Backend) -> None:
        self.inner = inner
        self.name = inner.name
        self.elapsed = 0.0

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        t0 = time.perf_counter()
        try:
            return await self.inner.generate(request)
        finally:
            self.elapsed += time.perf_counter() - t0

    async def logprobs(
        self, messages: Sequence[ChatMessage], completion: str
    ) -> tuple[TokenLogprob, ...]:
        return await self.inner.logprobs(messages, completion)

    async def health(self) -> HealthStatus:
        return await self.inner.health()

    async def aclose(self) -> None:
        await self.inner.aclose()


def pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q))


async def bench(
    cfg: CascadeConfig, calib: Path, profile: str | None, n: int, max_tokens: int
) -> dict[str, Any]:
    router = build_router(cfg, calib)
    timed = [TimedBackend(s.backend) for s in router.stages]
    router.stages = [
        StageRuntime(t, s.scorer, s.self_consistency_k, s.sample_temperature)
        for t, s in zip(timed, router.stages, strict=True)
    ]
    prof = router.select_profile(profile) if profile else None
    overhead, total = [], []
    for i in range(n + 20):  # first 20 are warm-up
        req = GenerationRequest(
            messages=(ChatMessage(role="user", content=f"benchmark question {i}"),),
            params=SamplingParams(max_tokens=max_tokens),
        )
        before = sum(t.elapsed for t in timed)
        t0 = time.perf_counter()
        await router.route(req, prof)
        dt = time.perf_counter() - t0
        if i >= 20:
            total.append(dt)
            overhead.append(dt - (sum(t.elapsed for t in timed) - before))
    o, t = np.array(overhead), np.array(total)
    for s in timed:
        await s.aclose()
    return {
        "n": n,
        "profile": prof.name if prof else "always-largest",
        "overhead_ms": {f"p{q}": 1e3 * pct(o, q) for q in (50, 95, 99)}
        | {"mean": 1e3 * float(o.mean())},
        "total_ms": {f"p{q}": 1e3 * pct(t, q) for q in (50, 95, 99)}
        | {"mean": 1e3 * float(t.mean())},
        "overhead_fraction_of_total_mean": float(o.sum() / t.sum()),
        "raw_overhead_s": o.tolist(),
        "raw_total_s": t.tolist(),
    }


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cascade", type=Path, required=True)
    ap.add_argument("--calibration-dir", type=Path, required=True)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = CascadeConfig.from_yaml(args.cascade)
    mock = all(s.backend == "mock" for s in cfg.stages)
    out = run_dir(
        args.out, "overhead", mock=mock, config=vars(args) | {"cascade": str(args.cascade)}
    )
    res = asyncio.run(bench(cfg, args.calibration_dir, args.profile, args.n, args.max_tokens))
    dump_json(out / "overhead.json", res)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("raw")}, indent=2))
    print(out)
    return out


if __name__ == "__main__":
    main()
