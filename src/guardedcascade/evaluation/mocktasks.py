"""Mock "datasets" for smoke-testing the experiment pipeline without hardware.

Two mock tasks with different difficulty mixes give the shift experiment something to
detect. **Outputs are never results**, and the scripts refuse to write mock runs under
``results/``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from guardedcascade.backends.mock import default_answer, prompt_difficulty
from guardedcascade.collect import ExampleRecord, collect_example
from guardedcascade.data.tasks import assign_split
from guardedcascade.energy import EnergyAccountant
from guardedcascade.router import StageRuntime, generic_extract
from guardedcascade.types import ChatMessage


def _grader(truth: str) -> Callable[[str], bool]:
    def grade(text: str) -> bool:
        return generic_extract(text) == truth

    return grade


def mock_prompts(task: str, n: int) -> list[str]:
    """``mock_easy`` keeps prompts with difficulty < 0.7 and ``mock_hard`` keeps > 0.3."""
    out: list[str] = []
    i = 0
    while len(out) < n:
        p = f"{task}-question-{i}"
        d = prompt_difficulty(p)
        if (task == "mock_easy" and d < 0.7) or (task == "mock_hard" and d > 0.3) or task == "mock":
            out.append(p)
        i += 1
    return out


async def collect_mock(
    task: str,
    n: int,
    stages: Sequence[StageRuntime],
    energy: EnergyAccountant,
    *,
    split_seed: int = 0,
    calibration_frac: float = 0.5,
) -> list[ExampleRecord]:
    records = []
    for i, prompt in enumerate(mock_prompts(task, n)):
        uid = f"{task}/{i}"
        records.append(
            await collect_example(
                uid,
                assign_split(uid, split_seed, calibration_frac),
                (ChatMessage(role="user", content=prompt),),
                stages,
                grade=_grader(default_answer(prompt)),
                extract=generic_extract,
                energy=energy,
                task=task,
            )
        )
    return records
