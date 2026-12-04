"""Benchmark tasks: example schema, prompts, converters from raw rows, splits and grading.

Converters (``from_*_row``) are pure functions of a raw dataset row, unit-tested offline.
Downloading is done by :func:`load_examples` (needs the ``experiments`` extra) with pinned
dataset revisions from ``configs/datasets.yaml``.

**Splits** are assigned per example by hashing ``(seed, uid)``. Membership is stable,
independent of row order, and documented. The test split is never used for tuning.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from guardedcascade.grading.extract import (
    extract_choice,
    extract_code,
    extract_number,
    gsm8k_gold,
    numbers_equal,
)
from guardedcascade.grading.sandbox import run_python
from guardedcascade.types import ChatMessage

TaskName = Literal["gsm8k", "mmlu", "arc_challenge", "mbpp", "humaneval"]
Split = Literal["calibration", "test"]

LETTERS = "ABCDEFGH"

SYSTEM_PROMPT = "You are a helpful, precise assistant."
_GSM_INSTR = (
    "Solve the following math problem step by step. "
    'End your response with "The answer is N." where N is the final number.'
)
_MC_INSTR = (
    "Answer the following multiple-choice question. Think briefly, then end your response "
    'with "The answer is X." where X is the letter of the correct option.'
)
_CODE_INSTR = (
    "Write a Python function that solves the task below. Return only the complete code in "
    "a single ```python code block, with no explanation."
)


class Example(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    uid: str
    task: TaskName
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    gold: str
    letters: str = ""  # valid choices for multiple-choice tasks
    test_program: str = ""  # for code tasks: test code appended after the solution
    meta: dict[str, Any] = Field(default_factory=dict)


def _chat(user: str) -> tuple[ChatMessage, ...]:
    return (
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user),
    )


def assign_split(uid: str, seed: int = 0, calibration_frac: float = 0.5) -> Split:
    """Deterministic per-example split assignment (independent of row order)."""
    h = hashlib.sha256(f"gc-split|{seed}|{uid}".encode()).digest()
    u = int.from_bytes(h[:8], "little") / 2.0**64
    return "calibration" if u < calibration_frac else "test"


# ---------------------------------------------------------------------------- converters


def from_gsm8k_row(row: Mapping[str, Any], idx: int) -> Example:
    return Example(
        uid=f"gsm8k/{idx}",
        task="gsm8k",
        messages=_chat(f"{_GSM_INSTR}\n\nProblem: {row['question']}"),
        gold=gsm8k_gold(str(row["answer"])),
    )


def _mc_prompt(question: str, choices: list[str]) -> tuple[str, str]:
    letters = LETTERS[: len(choices)]
    opts = "\n".join(f"{letter}. {c}" for letter, c in zip(letters, choices, strict=True))
    return f"{_MC_INSTR}\n\nQuestion: {question}\n{opts}", letters


def from_mmlu_row(row: Mapping[str, Any], idx: int) -> Example:
    """cais/mmlu rows: question, subject, choices (4), answer (int index)."""
    user, letters = _mc_prompt(str(row["question"]), [str(c) for c in row["choices"]])
    return Example(
        uid=f"mmlu/{row.get('subject', 'all')}/{idx}",
        task="mmlu",
        messages=_chat(user),
        gold=letters[int(row["answer"])],
        letters=letters,
        meta={"subject": row.get("subject", "")},
    )


def from_arc_row(row: Mapping[str, Any], idx: int) -> Example:
    """allenai/ai2_arc rows: id, question, choices{text,label}, answerKey (letter or digit)."""
    labels = [str(x) for x in row["choices"]["label"]]
    texts = [str(x) for x in row["choices"]["text"]]
    user, letters = _mc_prompt(str(row["question"]), texts)
    gold_pos = labels.index(str(row["answerKey"]))
    return Example(
        uid=f"arc/{row.get('id', idx)}",
        task="arc_challenge",
        messages=_chat(user),
        gold=letters[gold_pos],
        letters=letters,
    )


def from_mbpp_row(row: Mapping[str, Any], idx: int) -> Example:
    """MBPP (sanitized or full): task_id, prompt/text, code, test_list, test_imports."""
    text = str(row.get("prompt") or row.get("text"))
    tests = [str(t) for t in row["test_list"]]
    imports = [str(t) for t in row.get("test_imports") or []]
    user = f"{_CODE_INSTR}\n\nTask: {text}\nYour code should pass these tests:\n" + "\n".join(tests)
    return Example(
        uid=f"mbpp/{row.get('task_id', idx)}",
        task="mbpp",
        messages=_chat(user),
        gold=str(row.get("code", "")),
        test_program="\n".join([*imports, *tests]),
    )


def from_humaneval_row(row: Mapping[str, Any], idx: int) -> Example:
    """openai_humaneval: task_id, prompt, canonical_solution, test, entry_point."""
    user = f"{_CODE_INSTR}\n\nComplete this function:\n```python\n{row['prompt']}```"
    return Example(
        uid=f"humaneval/{row.get('task_id', idx)}",
        task="humaneval",
        messages=_chat(user),
        gold=str(row["prompt"]) + str(row["canonical_solution"]),
        test_program=f"{row['test']}\n\ncheck({row['entry_point']})\n",
        meta={"entry_point": row["entry_point"]},
    )


CONVERTERS = {
    "gsm8k": from_gsm8k_row,
    "mmlu": from_mmlu_row,
    "arc_challenge": from_arc_row,
    "mbpp": from_mbpp_row,
    "humaneval": from_humaneval_row,
}


# ------------------------------------------------------------------------------- grading


def extract_answer(example: Example, text: str) -> str | None:
    """Canonical answer used for grading and for self-consistency agreement."""
    if example.task == "gsm8k":
        return extract_number(text)
    if example.task in ("mmlu", "arc_challenge"):
        return extract_choice(text, example.letters)
    code = extract_code(text).strip()
    return code or None


def grade(example: Example, text: str, *, timeout_s: float = 10.0) -> bool:
    """True iff ``text`` (a model completion) answers ``example`` correctly."""
    ans = extract_answer(example, text)
    if ans is None:
        return False
    if example.task == "gsm8k":
        return numbers_equal(ans, example.gold)
    if example.task in ("mmlu", "arc_challenge"):
        return ans == example.gold
    return run_python(ans + "\n\n" + example.test_program, timeout_s=timeout_s).passed


# ------------------------------------------------------------------------------- loading


def convert_rows(task: TaskName, rows: Iterable[Mapping[str, Any]]) -> list[Example]:
    conv = CONVERTERS[task]
    return [conv(r, i) for i, r in enumerate(rows)]


def load_examples(
    task: TaskName,
    *,
    hf_path: str,
    hf_name: str | None,
    hf_split: str,
    revision: str,
    limit: int | None = None,
) -> list[Example]:  # pragma: no cover - network; exercised in experiments
    """Download (or read from HF cache) a pinned dataset revision and convert it."""
    from datasets import load_dataset  # type: ignore[import-not-found]  # noqa: PLC0415

    ds = load_dataset(hf_path, hf_name, split=hf_split, revision=revision)
    rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
    return convert_rows(task, rows)
