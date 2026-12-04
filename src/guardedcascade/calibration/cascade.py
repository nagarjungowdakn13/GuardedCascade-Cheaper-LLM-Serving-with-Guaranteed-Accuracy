"""Cascade calibration data and vectorized policy evaluation.

A *K*-stage cascade is controlled by ``K-1`` thresholds ``λ = (λ_0, …, λ_{K-2})``. Query ``i``
is answered by the first stage ``k < K-1`` whose confidence score satisfies
``s[i, k] >= λ_k``. If there is none, the final (largest) stage answers. ``λ_k = -inf`` means
"always answer at k", and ``λ_k = +inf`` means "never answer at k".

All per-query quantities are precomputed *offline* by running every stage on every
calibration query. Evaluating any threshold configuration is then a pure array operation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_CHUNK = 1024  # configs evaluated per block, to bound memory at n * _CHUNK * K


def vs_largest_loss(correct: npt.ArrayLike) -> FloatArray:
    """The headline loss: 1 if the answering stage is wrong while the largest model is right.

    Args:
        correct: ``(n, K)`` booleans, ``correct[i, k]`` = stage ``k`` answers query ``i``
            correctly.

    Returns:
        ``(n, K)`` losses in {0, 1}; the last column is identically 0.

    Note:
        For any policy, ``acc(largest) − acc(cascade) ≤ E[loss]``. Bounding the expected loss
        by α therefore bounds the accuracy drop relative to always-largest by α.
    """
    c = np.asarray(correct, dtype=bool)
    if c.ndim != 2 or c.shape[1] < 2:
        raise ValueError(f"correct must have shape (n, K>=2), got {c.shape}")
    largest = c[:, -1:]
    return np.asarray((~c) & largest, dtype=np.float64)


@dataclass(frozen=True)
class CascadeData:
    """Per-query, per-stage quantities for calibration.

    Attributes:
        scores: ``(n, K-1)`` confidence of stage ``k``'s answer (higher = more confident).
        stage_loss: ``(n, K)`` loss incurred if stage ``k`` answers, in ``[0, bound]``.
        stage_cost: ``(n, K)`` cost (e.g. joules) of *running* stage ``k`` on query ``i``,
            including any signal overhead such as self-consistency samples. The cost of
            answering at stage ``k`` is the cumulative sum over stages ``0..k``.
        bound: upper bound ``B`` on the loss.
    """

    scores: FloatArray
    stage_loss: FloatArray
    stage_cost: FloatArray
    bound: float = 1.0

    def __post_init__(self) -> None:
        s, loss, c = self.scores, self.stage_loss, self.stage_cost
        if loss.ndim != 2 or loss.shape[1] < 2:
            raise ValueError(f"stage_loss must be (n, K>=2), got {loss.shape}")
        n, k = loss.shape
        if s.shape != (n, k - 1):
            raise ValueError(f"scores must be {(n, k - 1)}, got {s.shape}")
        if c.shape != (n, k):
            raise ValueError(f"stage_cost must be {(n, k)}, got {c.shape}")
        if not self.bound > 0:
            raise ValueError("bound must be positive")
        if np.any(loss < 0) or np.any(loss > self.bound):
            raise ValueError(f"losses must lie in [0, {self.bound}]")
        if np.isnan(s).any() or np.isnan(c).any():
            raise ValueError("NaN in scores or costs")
        if np.any(c < 0):
            raise ValueError("costs must be non-negative")

    @classmethod
    def from_arrays(
        cls,
        scores: npt.ArrayLike,
        stage_loss: npt.ArrayLike,
        stage_cost: npt.ArrayLike,
        bound: float = 1.0,
    ) -> CascadeData:
        return cls(
            np.asarray(scores, dtype=np.float64),
            np.asarray(stage_loss, dtype=np.float64),
            np.asarray(stage_cost, dtype=np.float64),
            float(bound),
        )

    @property
    def n(self) -> int:
        return int(self.stage_loss.shape[0])

    @property
    def num_stages(self) -> int:
        return int(self.stage_loss.shape[1])

    def subset(self, idx: npt.ArrayLike) -> CascadeData:
        i = np.asarray(idx)
        return CascadeData(self.scores[i], self.stage_loss[i], self.stage_cost[i], self.bound)


def final_stage(scores: FloatArray, configs: FloatArray) -> IntArray:
    """Index of the answering stage for every (query, config) pair.

    Args:
        scores: ``(n, S)`` with ``S = K-1``.
        configs: ``(m, S)`` threshold vectors.

    Returns:
        ``(n, m)`` int array with values in ``0..S`` (``S`` = the final stage).
    """
    scores = np.asarray(scores, dtype=np.float64)
    configs = np.atleast_2d(np.asarray(configs, dtype=np.float64))
    n, s = scores.shape
    if configs.shape[1] != s:
        raise ValueError(f"configs must have {s} columns, got {configs.shape[1]}")
    out = np.empty((n, configs.shape[0]), dtype=np.int64)
    for start in range(0, configs.shape[0], _CHUNK):
        block = configs[start : start + _CHUNK]
        accept = scores[:, None, :] >= block[None, :, :]  # (n, m_b, S)
        any_acc = accept.any(axis=2)
        first = accept.argmax(axis=2)
        out[:, start : start + block.shape[0]] = np.where(any_acc, first, s)
    return out


def evaluate(data: CascadeData, configs: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Per-query loss and cost of each configuration.

    Returns:
        ``(loss, cost)``, each ``(n, m)``.
    """
    cfg = np.atleast_2d(np.asarray(configs, dtype=np.float64))
    k = final_stage(data.scores, cfg)
    loss = np.take_along_axis(data.stage_loss, k, axis=1)
    cum_cost = np.cumsum(data.stage_cost, axis=1)
    cost = np.take_along_axis(cum_cost, k, axis=1)
    return loss, cost


def always_largest(num_stages: int) -> FloatArray:
    """The trivially safe configuration: escalate every query to the final stage."""
    return np.full(num_stages - 1, np.inf)
