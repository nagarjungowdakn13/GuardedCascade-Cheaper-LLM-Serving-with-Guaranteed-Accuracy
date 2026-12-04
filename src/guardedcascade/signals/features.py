"""Difficulty signals computed from a stage's own generation.

All signals are oriented so that **higher = more confident**. Entropy is therefore
reported negated as ``neg_entropy``.

Signals and their extra cost:

* ``mean_logprob``, ``min_logprob``: free (logprobs come with the greedy answer).
* ``neg_entropy``: free; mean per-token entropy of the *top-k* distribution, with the
  residual mass ``1 - Σ top-k`` treated as a single extra outcome. This is a lower bound on
  the full-vocabulary entropy, and the approximation is documented in results.
* ``self_consistency``: costs ``k`` extra sampled generations; the fraction of samples whose
  extracted answer agrees with the greedy answer. The caller must add the sampling energy to
  the stage cost (see ``CascadeData.stage_cost``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

from guardedcascade.types import Completion, GenerationResult

SIGNAL_NAMES = ("mean_logprob", "min_logprob", "neg_entropy", "self_consistency")

Extractor = Callable[[str], str | None]


def mean_logprob(c: Completion) -> float:
    if not c.tokens:
        return float("-inf")
    return sum(t.logprob for t in c.tokens) / len(c.tokens)


def min_logprob(c: Completion) -> float:
    if not c.tokens:
        return float("-inf")
    return min(t.logprob for t in c.tokens)


def topk_entropy(top: Sequence[tuple[str, float]]) -> float:
    """Entropy (nats) of a top-k distribution plus one residual bucket."""
    probs = [math.exp(lp) for _, lp in top]
    total = sum(probs)
    if total > 1.0:  # numerical noise or unnormalized engine output
        probs = [p / total for p in probs]
        total = 1.0
    residual = max(0.0, 1.0 - total)
    return -sum(p * math.log(p) for p in [*probs, residual] if p > 0)


def neg_entropy(c: Completion) -> float:
    toks = [t for t in c.tokens if t.top]
    if not toks:
        return float("-inf")
    return -sum(topk_entropy(t.top) for t in toks) / len(toks)


def agreement(reference: str | None, samples: Sequence[str | None]) -> float:
    """Fraction of samples whose answer equals ``reference``; 0 if no answer was extracted."""
    if reference is None or not samples:
        return 0.0
    return sum(s == reference for s in samples) / len(samples)


def majority(answers: Sequence[str | None]) -> tuple[str | None, float]:
    """Most common non-null answer and its share of *all* answers."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0.0
    ans, count = Counter(valid).most_common(1)[0]
    return ans, count / len(answers)


def compute_signals(
    greedy: GenerationResult,
    extract: Extractor,
    samples: GenerationResult | None = None,
) -> dict[str, float]:
    """All available signals for one query at one stage.

    Args:
        greedy: the greedy (temperature 0) generation whose answer would be returned.
        extract: maps completion text to a canonical answer (task-specific grader).
        samples: optional extra sampled generations for self-consistency.
    """
    c = greedy.completions[0]
    out = {
        "mean_logprob": mean_logprob(c),
        "min_logprob": min_logprob(c),
        "neg_entropy": neg_entropy(c),
    }
    if samples is not None:
        ref = extract(c.text)
        out["self_consistency"] = agreement(ref, [extract(s.text) for s in samples.completions])
    return out
