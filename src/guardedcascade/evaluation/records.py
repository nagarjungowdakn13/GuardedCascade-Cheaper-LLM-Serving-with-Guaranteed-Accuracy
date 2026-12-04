"""Load collected records into arrays for evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.cascade import CascadeData, vs_largest_loss
from guardedcascade.collect import ExampleRecord
from guardedcascade.signals.scorer import Scorer

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
CostKind = str  # "joules" | "latency" | "tokens"


def save_records(path: Path, records: Iterable[ExampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def load_records(path: Path) -> list[ExampleRecord]:
    with path.open(encoding="utf-8") as f:
        return [ExampleRecord.model_validate_json(line) for line in f if line.strip()]


@dataclass(frozen=True)
class RecordArrays:
    """Column view of complete records (any record with a stage error is dropped)."""

    uids: tuple[str, ...]
    tasks: tuple[str, ...]
    splits: tuple[str, ...]
    prompts: tuple[str, ...]
    stage_names: tuple[str, ...]
    signals: tuple[tuple[dict[str, float], ...], ...]  # [stage][example]
    correct: BoolArray  # (n, K)
    joules: FloatArray | None  # (n, K) greedy-call energy, None if not measured
    sc_joules: FloatArray | None  # (n, K) self-consistency energy
    latency: FloatArray  # (n, K)
    sc_latency: FloatArray
    tokens: FloatArray  # (n, K)
    sc_tokens: FloatArray
    dropped: int

    @property
    def n(self) -> int:
        return len(self.uids)

    @classmethod
    def from_records(cls, records: Sequence[ExampleRecord]) -> RecordArrays:
        good = [r for r in records if all(s.error is None for s in r.stages)]
        if not good:
            raise ValueError("no complete records")
        names = tuple(s.stage for s in good[0].stages)
        k = len(names)
        for r in good:
            if tuple(s.stage for s in r.stages) != names:
                raise ValueError(f"record {r.uid} has a different stage list")

        def mat(fn: object) -> FloatArray:
            return np.array([[fn(s) for s in r.stages] for r in good], dtype=np.float64)  # type: ignore[operator]

        has_j = all(s.joules is not None for r in good for s in r.stages)
        return cls(
            uids=tuple(r.uid for r in good),
            tasks=tuple(r.task for r in good),
            splits=tuple(r.split for r in good),
            prompts=tuple(r.prompt for r in good),
            stage_names=names,
            signals=tuple(tuple(r.stages[j].signals for r in good) for j in range(k)),
            correct=np.array([[s.correct for s in r.stages] for r in good], dtype=bool),
            joules=mat(lambda s: s.joules) if has_j else None,
            sc_joules=mat(lambda s: s.sc_joules or 0.0) if has_j else None,
            latency=mat(lambda s: s.latency_s),
            sc_latency=mat(lambda s: s.sc_latency_s),
            tokens=mat(lambda s: s.prompt_tokens + s.completion_tokens),
            sc_tokens=mat(lambda s: s.sc_tokens),
            dropped=len(records) - len(good),
        )

    def subset(self, idx: npt.ArrayLike) -> RecordArrays:
        i = np.asarray(idx, dtype=np.int64)

        def pick(t: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(t[j] for j in i)

        def opt(a: FloatArray | None) -> FloatArray | None:
            return None if a is None else a[i]

        return RecordArrays(
            uids=pick(self.uids),
            tasks=pick(self.tasks),
            splits=pick(self.splits),
            prompts=pick(self.prompts),
            stage_names=self.stage_names,
            signals=tuple(tuple(s[j] for j in i) for s in self.signals),
            correct=self.correct[i],
            joules=opt(self.joules),
            sc_joules=opt(self.sc_joules),
            latency=self.latency[i],
            sc_latency=self.sc_latency[i],
            tokens=self.tokens[i],
            sc_tokens=self.sc_tokens[i],
            dropped=0,
        )

    def stage_cost(self, kind: CostKind, include_sc: bool) -> FloatArray:
        if kind == "joules":
            if self.joules is None or self.sc_joules is None:
                raise ValueError("energy was not measured for these records")
            base, extra = self.joules, self.sc_joules
        elif kind == "latency":
            base, extra = self.latency, self.sc_latency
        elif kind == "tokens":
            base, extra = self.tokens, self.sc_tokens
        else:
            raise ValueError(f"unknown cost kind {kind!r}")
        out = base.copy()
        if include_sc:
            out[:, :-1] += extra[:, :-1]  # final stage never runs self-consistency
        return out

    def cascade_data(
        self, scorers: dict[str, Scorer], cost: CostKind = "joules", include_sc: bool = True
    ) -> CascadeData:
        k = len(self.stage_names)
        scores = np.column_stack(
            [scorers[self.stage_names[j]].score(self.signals[j]) for j in range(k - 1)]
        )
        return CascadeData.from_arrays(
            scores, vs_largest_loss(self.correct), self.stage_cost(cost, include_sc)
        )


def stable_fraction(uid: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}|{uid}".encode()).digest()
    return int.from_bytes(h[:8], "little") / 2.0**64


def records_from_jsonl_dir(directory: Path) -> list[ExampleRecord]:
    out: list[ExampleRecord] = []
    for p in sorted(directory.glob("*.jsonl")):
        out.extend(load_records(p))
    return out


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8", newline="\n")
