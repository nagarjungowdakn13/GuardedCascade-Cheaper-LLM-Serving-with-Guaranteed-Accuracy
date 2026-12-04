"""Wire a :class:`CascadeRouter` from configuration and calibration artifacts.

Calibration directory layout::

    <calibration_dir>/scorers.json          {"<stage>": Scorer, ...}   (optional)
    <calibration_dir>/profiles/<name>.json  CalibrationProfile          (zero or more)

With no profiles, every request goes to the largest model (always-largest is trivially
safe). With no scorer for a stage, the identity scorer on ``mean_logprob`` is used.
"""

from __future__ import annotations

import json
from pathlib import Path

from guardedcascade.backends import build_backend
from guardedcascade.calibration.api import CalibrationProfile
from guardedcascade.config import CascadeConfig
from guardedcascade.energy import EnergyAccountant, make_accountant
from guardedcascade.router import CascadeRouter, StageRuntime
from guardedcascade.signals.scorer import Scorer

DEFAULT_SCORER = Scorer.identity("mean_logprob")


def load_scorers(calibration_dir: Path) -> dict[str, Scorer]:
    p = calibration_dir / "scorers.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: Scorer.model_validate(v) for k, v in raw.items()}


def save_scorers(calibration_dir: Path, scorers: dict[str, Scorer]) -> None:
    calibration_dir.mkdir(parents=True, exist_ok=True)
    data = {k: v.model_dump(mode="json") for k, v in scorers.items()}
    (calibration_dir / "scorers.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8", newline="\n"
    )


def load_profiles(calibration_dir: Path) -> dict[str, CalibrationProfile]:
    d = calibration_dir / "profiles"
    if not d.is_dir():
        return {}
    out = {}
    for f in sorted(d.glob("*.json")):
        prof = CalibrationProfile.model_validate_json(f.read_text(encoding="utf-8"))
        out[prof.name] = prof
    return out


def save_profile(calibration_dir: Path, profile: CalibrationProfile) -> Path:
    d = calibration_dir / "profiles"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{profile.name}.json"
    p.write_text(profile.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    return p


def make_energy(cfg: CascadeConfig) -> EnergyAccountant:
    jpt = {s.name: float(s.options.get("joules_per_token", 0.0)) for s in cfg.stages}
    return make_accountant(cfg.energy, jpt)


def build_stages(cfg: CascadeConfig, scorers: dict[str, Scorer]) -> list[StageRuntime]:
    return [
        StageRuntime(
            backend=build_backend(s),
            scorer=scorers.get(s.name, DEFAULT_SCORER),
            self_consistency_k=s.self_consistency_k,
            sample_temperature=s.sample_temperature,
        )
        for s in cfg.stages
    ]


def build_router(cfg: CascadeConfig, calibration_dir: Path) -> CascadeRouter:
    scorers = load_scorers(calibration_dir)
    return CascadeRouter(
        build_stages(cfg, scorers),
        load_profiles(calibration_dir),
        energy=make_energy(cfg),
    )
