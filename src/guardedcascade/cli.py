"""Command-line entry point: ``guardedcascade {serve,calibrate-mock}``."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np

from guardedcascade.api.service import build_stages, make_energy, save_profile, save_scorers
from guardedcascade.backends.mock import MockBackend
from guardedcascade.calibration.api import CalibrationSettings, RiskTarget, calibrate
from guardedcascade.collect import ExampleRecord, to_cascade_data
from guardedcascade.config import CascadeConfig, ServerSettings
from guardedcascade.evaluation.mocktasks import collect_mock
from guardedcascade.signals.scorer import Scorer

DEFAULT_TARGETS = ("0.05", "0.10", "0.05:0.10", "0.10:0.10")


def _parse_target(s: str) -> RiskTarget:
    a, _, d = s.partition(":")
    return RiskTarget(alpha=float(a), delta=float(d) if d else None)


def _profile_name(t: RiskTarget) -> str:
    base = f"a{t.alpha:g}"
    return f"{base}-d{t.delta:g}" if t.delta is not None else f"{base}-crc"


async def _collect_mock(cfg: CascadeConfig, n: int, seed: int) -> list[ExampleRecord]:
    stages = build_stages(cfg, {})
    if not all(isinstance(s.backend, MockBackend) for s in stages):
        raise SystemExit("calibrate-mock only works with an all-mock cascade config")
    records = await collect_mock("mock", n, stages, make_energy(cfg), split_seed=seed)
    return [r.model_copy(update={"split": "calibration"}) for r in records]


def calibrate_mock(args: argparse.Namespace) -> None:
    """Demonstration pipeline on the mock cascade (NOT a result; mock data only)."""
    cfg = CascadeConfig.from_yaml(args.config)
    records = asyncio.run(_collect_mock(cfg, args.n, args.seed))
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(records))
    n_train = int(0.2 * len(records))
    train = [records[i] for i in idx[:n_train]]  # scorer training only
    cal = [records[i] for i in idx[n_train:]]  # calibration (selection + certification)
    signals = ["mean_logprob", "min_logprob", "neg_entropy"]
    scorers = {
        s.name: Scorer.fit_logistic(
            [r.stages[j].signals for r in train], [r.stages[j].correct for r in train], signals
        )
        for j, s in enumerate(cfg.stages[:-1])
    }
    save_scorers(args.out, scorers)
    data = to_cascade_data(cal, scorers, cost="joules")
    for t in args.target or list(DEFAULT_TARGETS):
        target = _parse_target(t)
        prof = calibrate(
            data,
            target,
            settings=CalibrationSettings(seed=args.seed),
            stage_names=cfg.names,
            name=_profile_name(target),
        )
        path = save_profile(args.out, prof)
        print(f"{prof.name}: thresholds={prof.thresholds} feasible={prof.feasible} -> {path}")


def serve(args: argparse.Namespace) -> None:
    import uvicorn  # noqa: PLC0415

    from guardedcascade.api.app import create_app  # noqa: PLC0415

    st = ServerSettings()
    overrides = {
        k: v
        for k, v in {
            "cascade_config": args.config,
            "calibration_dir": args.calibration_dir,
            "host": args.host,
            "port": args.port,
        }.items()
        if v is not None
    }
    st = st.model_copy(update=overrides)
    uvicorn.run(create_app(st), host=st.host, port=st.port, log_config=None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="guardedcascade")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the OpenAI-compatible API server")
    s.add_argument("--config", type=Path)
    s.add_argument("--calibration-dir", type=Path)
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.set_defaults(fn=serve)

    c = sub.add_parser("calibrate-mock", help="demo calibration on the mock cascade")
    c.add_argument("--config", type=Path, default=Path("configs/cascade.mock.yaml"))
    c.add_argument("--out", type=Path, default=Path("calibration/mock"))
    c.add_argument("--n", type=int, default=3000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--target", action="append", help="alpha or alpha:delta (repeatable)")
    c.set_defaults(fn=calibrate_mock)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
