from __future__ import annotations

import math

import numpy as np
import pytest

from guardedcascade.backends import MockBackend
from guardedcascade.signals import Scorer, compute_signals
from guardedcascade.signals.features import agreement, majority, topk_entropy
from guardedcascade.types import ChatMessage, GenerationRequest, SamplingParams


def test_topk_entropy() -> None:
    assert topk_entropy([("a", 0.0)]) == pytest.approx(0.0)
    half = math.log(0.5)
    assert topk_entropy([("a", half), ("b", half)]) == pytest.approx(math.log(2))
    # Residual mass counts as one extra outcome.
    assert topk_entropy([("a", half)]) == pytest.approx(math.log(2))


def test_agreement_and_majority() -> None:
    assert agreement("1", ["1", "2", "1", None]) == 0.5
    assert agreement(None, ["1"]) == 0.0
    assert majority(["a", "b", "a", None]) == ("a", 0.5)
    assert majority([None, None]) == (None, 0.0)


def _extract(t: str) -> str | None:
    return t.rsplit(" ", 1)[-1].rstrip(".")


async def test_signals_on_mock_are_informative() -> None:
    m = MockBackend("m", quality=0.5)
    rows, labels = [], []
    for i in range(400):
        msgs = (ChatMessage(role="user", content=f"q{i}"),)
        greedy = await m.generate(GenerationRequest(messages=msgs))
        samples = await m.generate(
            GenerationRequest(messages=msgs, params=SamplingParams(n=5, temperature=1.0))
        )
        rows.append(compute_signals(greedy, _extract, samples))
        labels.append(m.is_correct(f"q{i}"))
    y = np.array(labels)
    for name in ("mean_logprob", "min_logprob", "neg_entropy", "self_consistency"):
        s = np.array([r[name] for r in rows])
        auroc = (s[y][:, None] > s[~y][None, :]).mean() + 0.5 * (
            s[y][:, None] == s[~y][None, :]
        ).mean()
        assert auroc > 0.6, (name, auroc)

    scorer = Scorer.fit_logistic(rows[:200], labels[:200], ["mean_logprob", "self_consistency"])
    p = scorer.score(rows[200:])
    assert np.all((p >= 0) & (p <= 1))
    yt = y[200:]
    assert (p[yt][:, None] > p[~yt][None, :]).mean() > 0.7
    again = Scorer.model_validate_json(scorer.model_dump_json())
    np.testing.assert_allclose(again.score(rows[200:]), p)


def test_identity_scorer_handles_infinities() -> None:
    s = Scorer.identity("mean_logprob")
    out = s.score([{"mean_logprob": float("-inf")}, {"mean_logprob": -0.5}])
    assert np.isfinite(out).all()
    assert out[0] < out[1]
