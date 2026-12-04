from __future__ import annotations

import os

import pytest

from guardedcascade.data.tasks import (
    assign_split,
    from_arc_row,
    from_gsm8k_row,
    from_humaneval_row,
    from_mbpp_row,
    from_mmlu_row,
    grade,
)
from guardedcascade.grading.extract import (
    canonical_number,
    extract_choice,
    extract_code,
    extract_number,
    gsm8k_gold,
    numbers_equal,
)
from guardedcascade.grading.sandbox import docker_command, run_python


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so 3 + 4 = 7. The answer is 7.", "7"),
        ("The answer is $1,234.50", "1234.5"),
        ("#### 42", "42"),
        ("We get \\boxed{-3}", "-3"),
        ("First 10 apples, then 12 more: 22", "22"),
        ("The answer is: 18.0.", "18"),
        ("no numbers here", None),
        ("2 cats. The answer is 5. Check: 5 = 5", "5"),
    ],
)
def test_extract_number(text: str, expected: str | None) -> None:
    assert extract_number(text) == expected


def test_canonical_and_equal() -> None:
    assert canonical_number("1,000") == "1000"
    assert canonical_number("abc") is None
    assert numbers_equal("3", "3.0000001")
    assert not numbers_equal("3", "4")
    assert not numbers_equal(None, "4")
    assert gsm8k_gold("blah <<2*3=6>>6\n#### 6") == "6"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The answer is (B).", "B"),
        ("Answer: c", "C"),
        ("D. Because the mitochondria...", "D"),
        ("I think (A) is wrong, the correct is (C)", "C"),
        ("A", "A"),
        ("A cat is an animal", None),
        ("The answer is E.", None),  # not a valid option for ABCD
    ],
)
def test_extract_choice(text: str, expected: str | None) -> None:
    assert extract_choice(text, "ABCD") == expected


def test_extract_code() -> None:
    assert extract_code("Here:\n```python\ndef f():\n    return 1\n```\nDone") == (
        "def f():\n    return 1\n"
    )
    assert extract_code("def g(): pass") == "def g(): pass"


# ------------------------------------------------------------------------------ sandbox


def test_sandbox_pass_and_fail() -> None:
    assert run_python("assert 1 + 1 == 2").passed
    r = run_python("assert 1 + 1 == 3")
    assert not r.passed
    assert "AssertionError" in r.stderr


def test_sandbox_timeout() -> None:
    r = run_python("while True: pass", timeout_s=1.0)
    assert r.timed_out
    assert not r.passed


def test_sandbox_blocks_network_and_subprocess() -> None:
    net = run_python("import socket\nsocket.create_connection(('example.com', 80), timeout=2)")
    assert not net.passed
    sp = run_python("import subprocess\nsubprocess.run(['echo', 'hi'])")
    assert not sp.passed
    assert "blocked" in sp.stderr
    rm = run_python("import os\nos.remove('x')")
    assert "blocked" in rm.stderr


def test_sandbox_output_is_capped() -> None:
    r = run_python("print('x' * 10_000_000)", timeout_s=10)
    assert len(r.stdout) <= 16_384


def test_sandbox_isolated_env() -> None:
    os.environ["GC_SECRET_TEST"] = "leak"
    try:
        r = run_python("import os\nassert 'GC_SECRET_TEST' not in os.environ")
    finally:
        del os.environ["GC_SECRET_TEST"]
    assert r.passed, r.stderr


@pytest.mark.skipif(os.name != "posix", reason="rlimits are POSIX-only")
def test_sandbox_memory_limit() -> None:
    r = run_python("x = bytearray(4 * 1024**3)", memory_mb=512)
    assert not r.passed


# --------------------------------------------------------------------------- converters


def test_gsm8k_example_and_grade() -> None:
    ex = from_gsm8k_row({"question": "1+1?", "answer": "1+1=<<1+1=2>>2\n#### 2"}, 0)
    assert ex.gold == "2"
    assert grade(ex, "The answer is 2.")
    assert not grade(ex, "The answer is 3.")
    assert not grade(ex, "I don't know")


def test_mmlu_and_arc() -> None:
    m = from_mmlu_row({"question": "q", "choices": ["a", "b", "c", "d"], "answer": 2}, 0)
    assert m.gold == "C"
    assert m.letters == "ABCD"
    assert grade(m, "The answer is C.")
    arc = from_arc_row(
        {
            "id": "x1",
            "question": "q",
            "choices": {"text": ["p", "q", "r"], "label": ["1", "2", "3"]},
            "answerKey": "3",
        },
        0,
    )
    assert arc.gold == "C"
    assert arc.letters == "ABC"
    assert "C. r" in arc.messages[-1].content


def test_mbpp_grade_uses_sandbox() -> None:
    ex = from_mbpp_row(
        {
            "task_id": 1,
            "prompt": "add two numbers",
            "code": "def add(a,b): return a+b",
            "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
            "test_imports": [],
        },
        0,
    )
    assert grade(ex, "```python\ndef add(a, b):\n    return a + b\n```")
    assert not grade(ex, "```python\ndef add(a, b):\n    return a - b\n```")


def test_humaneval_grade() -> None:
    ex = from_humaneval_row(
        {
            "task_id": "HumanEval/0",
            "prompt": "def inc(x):\n",
            "canonical_solution": "    return x + 1\n",
            "test": "def check(f):\n    assert f(1) == 2\n",
            "entry_point": "inc",
        },
        0,
    )
    assert grade(ex, ex.gold)
    assert not grade(ex, "def inc(x):\n    return x\n")


def test_split_assignment_is_stable_and_balanced() -> None:
    uids = [f"gsm8k/{i}" for i in range(4000)]
    a = [assign_split(u, seed=0) for u in uids]
    assert a == [assign_split(u, seed=0) for u in uids]
    frac = sum(s == "calibration" for s in a) / len(a)
    assert 0.47 < frac < 0.53
    assert a != [assign_split(u, seed=1) for u in uids]


def test_docker_command_is_locked_down() -> None:
    cmd = docker_command("/tmp/x", memory_mb=256, timeout_s=7)
    joined = " ".join(cmd)
    flags = (
        "--network none", "--read-only", "--cap-drop ALL", "--pids-limit 64",
        "no-new-privileges", "--memory 256m", "/tmp/x:/sandbox:ro", "timeout -s KILL 7 python -I",
    )  # fmt: skip
    for flag in flags:
        assert flag in joined


def test_unknown_sandbox_backend() -> None:
    with pytest.raises(ValueError, match="unknown sandbox"):
        run_python("pass", backend="vm")


needs_docker = pytest.mark.skipif(
    os.environ.get("GC_TEST_DOCKER") != "1", reason="set GC_TEST_DOCKER=1 (CI docker job)"
)


@needs_docker
def test_docker_sandbox_runs_and_isolates() -> None:
    ok = run_python("assert sum(range(4)) == 6", backend="docker", timeout_s=20)
    assert ok.passed, ok.stderr
    assert not run_python("assert False", backend="docker", timeout_s=20).passed
    net = run_python(
        "import urllib.request\nurllib.request.urlopen('http://1.1.1.1', timeout=3)",
        backend="docker",
        timeout_s=20,
    )
    assert not net.passed
    fs = run_python("open('/etc/evil', 'w').write('x')", backend="docker", timeout_s=20)
    assert not fs.passed
    loop = run_python("while True: pass", backend="docker", timeout_s=3)
    assert not loop.passed
    assert loop.timed_out
