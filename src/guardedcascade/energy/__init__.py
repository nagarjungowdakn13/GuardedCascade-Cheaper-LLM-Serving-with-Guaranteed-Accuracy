"""Energy accounting for cascade stage calls."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Mapping
from typing import Protocol

from guardedcascade.energy.meters import EnergyLedger, best_reader
from guardedcascade.types import GenerationResult

__all__ = [
    "EnergyAccountant",
    "LedgerAccountant",
    "NullAccountant",
    "SimulatedAccountant",
    "make_accountant",
]


class EnergyAccountant(Protocol):
    #: "nvml_counter", "nvml_power_sampling", "simulated" or "none". Shown in API metadata.
    source: str

    async def measure(
        self, stage: str, call: Awaitable[GenerationResult]
    ) -> tuple[GenerationResult, float | None]: ...


class NullAccountant:
    source = "none"

    async def measure(
        self,
        stage: str,  # noqa: ARG002
        call: Awaitable[GenerationResult],
    ) -> tuple[GenerationResult, float | None]:
        return await call, None


class SimulatedAccountant:
    """Mock-only: joules = per-stage J/token × tokens. NEVER a measurement."""

    source = "simulated"

    def __init__(self, joules_per_token: Mapping[str, float]) -> None:
        self.joules_per_token = dict(joules_per_token)

    async def measure(
        self, stage: str, call: Awaitable[GenerationResult]
    ) -> tuple[GenerationResult, float | None]:
        res = await call
        tokens = res.prompt_tokens + res.completion_tokens
        return res, self.joules_per_token.get(stage, 0.0) * tokens


class LedgerAccountant:
    """Real GPU energy via NVML with token-share attribution (see ``meters.py``)."""

    def __init__(self, ledger: EnergyLedger) -> None:
        self.ledger = ledger
        self.source = ledger.source

    async def measure(
        self,
        stage: str,  # noqa: ARG002
        call: Awaitable[GenerationResult],
    ) -> tuple[GenerationResult, float | None]:
        rid = uuid.uuid4().hex
        self.ledger.begin(rid)
        try:
            res = await call
        except BaseException:
            self.ledger.end(rid, 1)
            raise
        return res, self.ledger.end(rid, res.prompt_tokens + res.completion_tokens)


def make_accountant(
    kind: str, joules_per_token: Mapping[str, float] | None = None
) -> EnergyAccountant:
    if kind == "simulated":
        return SimulatedAccountant(joules_per_token or {})
    if kind == "nvml":
        reader = best_reader()
        if reader is None:
            raise RuntimeError("NVML energy requested but no NVML reader is available")
        return LedgerAccountant(EnergyLedger(reader))
    return NullAccountant()
