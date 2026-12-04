"""Turn a vector of difficulty signals into one confidence score per stage.

The router thresholds a single scalar per stage. A :class:`Scorer` maps named signals to that
scalar: either one signal used directly, or an L2-regularized logistic regression predicting
"this stage's answer is correct".

**A fitted scorer is part of the calibration design.** Fit it only on data disjoint from the
certification split, e.g. the selection split or a dedicated training split, or the
guarantee no longer holds. The hidden-state probe follows the same rule.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

FloatArray = npt.NDArray[np.float64]

_CLIP = 1e6  # replaces ±inf signals (e.g. empty completions) with a large finite value


def signal_matrix(rows: Sequence[Mapping[str, float]], names: Sequence[str]) -> FloatArray:
    x = np.array([[r[n] for n in names] for r in rows], dtype=np.float64)
    return np.clip(np.nan_to_num(x, nan=-_CLIP, posinf=_CLIP, neginf=-_CLIP), -_CLIP, _CLIP)


class Scorer(BaseModel):
    """Serializable scorer: ``score = w·standardize(x) + b`` (logistic) or a raw signal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signals: tuple[str, ...] = Field(min_length=1)
    kind: str = Field(pattern="^(identity|logistic)$")
    mean: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()
    bias: float = 0.0

    @classmethod
    def identity(cls, signal: str) -> Scorer:
        return cls(signals=(signal,), kind="identity")

    @classmethod
    def fit_logistic(
        cls,
        rows: Sequence[Mapping[str, float]],
        correct: npt.ArrayLike,
        signals: Sequence[str],
        l2: float = 1.0,
        iters: int = 100,
    ) -> Scorer:
        """Fit P(correct | signals) with Newton's method (IRLS) and an L2 penalty."""
        x = signal_matrix(rows, signals)
        y = np.asarray(correct, dtype=np.float64)
        if x.shape[0] != y.shape[0] or x.shape[0] == 0:
            raise ValueError("rows and labels must be non-empty and aligned")
        mu = x.mean(axis=0)
        sd = x.std(axis=0)
        sd[sd < 1e-12] = 1.0
        z = np.hstack([(x - mu) / sd, np.ones((x.shape[0], 1))])
        w = np.zeros(z.shape[1])
        reg = l2 * np.eye(z.shape[1])
        reg[-1, -1] = 0.0  # do not penalize the bias
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -30, 30)))
            grad = z.T @ (p - y) + reg @ w
            hess = (z * (p * (1 - p))[:, None]).T @ z + reg + 1e-9 * np.eye(z.shape[1])
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        return cls(
            signals=tuple(signals),
            kind="logistic",
            mean=tuple(mu.tolist()),
            scale=tuple(sd.tolist()),
            weights=tuple(w[:-1].tolist()),
            bias=float(w[-1]),
        )

    def score(self, rows: Sequence[Mapping[str, float]]) -> FloatArray:
        x = signal_matrix(rows, self.signals)
        if self.kind == "identity":
            return np.asarray(x[:, 0], dtype=np.float64)
        z = (x - np.asarray(self.mean)) / np.asarray(self.scale)
        logits = z @ np.asarray(self.weights) + self.bias
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30))), dtype=np.float64)

    def score_one(self, signals: Mapping[str, float]) -> float:
        return float(self.score([signals])[0])
