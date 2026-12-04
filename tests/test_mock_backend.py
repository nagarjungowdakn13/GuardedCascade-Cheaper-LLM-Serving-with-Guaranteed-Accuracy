from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from guardedcascade.backends import BackendError, MockBackend
from guardedcascade.backends.mock import default_answer, prompt_difficulty
from guardedcascade.types import ChatMessage, GenerationRequest, HealthState, SamplingParams


def req(text: str, **params: object) -> GenerationRequest:
    return GenerationRequest(
        messages=(ChatMessage(role="user", content=text),),
        params=SamplingParams.model_validate(params),
    )


@settings(max_examples=50, deadline=None)
@given(st.text(min_size=1, max_size=200), st.floats(0.0, 1.0))
async def test_generate_is_deterministic(text: str, quality: float) -> None:
    a = await MockBackend("m", quality=quality).generate(req(text))
    b = await MockBackend("m", quality=quality).generate(req(text))
    assert a == b


@settings(max_examples=50, deadline=None)
@given(st.text(min_size=1, max_size=200))
async def test_logprobs_are_valid(text: str) -> None:
    res = await MockBackend("m", quality=0.5).generate(req(text, top_logprobs=5))
    for c in res.completions:
        assert c.tokens, "logprobs requested but missing"
        for t in c.tokens:
            assert t.logprob <= 0.0
            assert math.isfinite(t.logprob)
            # Top-k probability mass must not exceed 1.
            assert sum(math.exp(lp) for _, lp in t.top) <= 1.0 + 1e-6


async def test_greedy_samples_identical_and_sampled_vary() -> None:
    m = MockBackend("m", quality=0.5)
    greedy = await m.generate(req("q", n=4, temperature=0.0))
    assert len({c.text for c in greedy.completions}) == 1
    # Over many prompts, temperature sampling must produce disagreement somewhere.
    disagreements = 0
    for i in range(100):
        r = await m.generate(req(f"question {i}", n=5, temperature=1.0))
        disagreements += len({c.text for c in r.completions}) > 1
    assert disagreements > 0


async def test_correct_answer_matches_oracle() -> None:
    m = MockBackend("m", quality=1.0)
    for i in range(50):
        key = f"p{i}"
        r = await m.generate(req(key))
        assert (default_answer(key) in r.text) == m.is_correct(key)


def test_quality_controls_accuracy() -> None:
    keys = [f"prompt-{i}" for i in range(4000)]
    accs = []
    for q in (0.3, 0.6, 0.9):
        m = MockBackend(f"q{q}", quality=q)
        accs.append(np.mean([m.is_correct(k) for k in keys]))
    assert accs[0] < accs[1] < accs[2]
    # With small model noise, accuracy should be close to quality.
    for q, a in zip((0.3, 0.6, 0.9), accs, strict=True):
        assert abs(a - q) < 0.05


async def test_confidence_is_informative() -> None:
    """Mean token logprob should be higher on correct answers (AUROC well above 0.5)."""
    m = MockBackend("m", quality=0.5)
    scores, labels = [], []
    for i in range(1000):
        key = f"k{i}"
        r = await m.generate(req(key))
        scores.append(np.mean([t.logprob for t in r.completions[0].tokens]))
        labels.append(m.is_correct(key))
    s, y = np.array(scores), np.array(labels)
    pos, neg = s[y], s[~y]
    auroc = (pos[:, None] > neg[None, :]).mean()
    assert auroc > 0.75


def test_difficulty_uniform() -> None:
    d = np.array([prompt_difficulty(f"x{i}") for i in range(5000)])
    assert d.min() >= 0.0
    assert d.max() < 1.0
    assert abs(d.mean() - 0.5) < 0.02


async def test_max_tokens_truncates() -> None:
    r = await MockBackend("m", quality=0.5).generate(req("q", max_tokens=2))
    assert r.completions[0].finish_reason == "length"
    assert r.completion_tokens == 2


async def test_score_fixed_completion() -> None:
    m = MockBackend("m", quality=0.9)
    msgs = (ChatMessage(role="user", content="easy?"),)
    good = await m.logprobs(msgs, f"The answer is {default_answer('easy?')}")
    bad = await m.logprobs(msgs, "The answer is definitely-wrong")
    assert len(good) == 4
    assert all(t.logprob <= 0 for t in good + bad)


@pytest.mark.parametrize(
    ("mode", "state"),
    [("none", HealthState.OK), ("flaky", HealthState.DEGRADED), ("down", HealthState.DOWN)],
)
async def test_fault_injection(mode: str, state: HealthState) -> None:
    m = MockBackend("m", quality=0.5, fail_mode=mode)  # type: ignore[arg-type]
    assert (await m.health()).state == state
    if mode == "down":
        with pytest.raises(BackendError) as exc:
            await m.generate(req("q"))
        assert exc.value.retryable


def test_rejects_bad_quality() -> None:
    with pytest.raises(ValueError, match="quality"):
        MockBackend("m", quality=1.5)
