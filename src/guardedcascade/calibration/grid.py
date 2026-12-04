"""Threshold grids, 1-D calibration paths and Pareto orderings.

Data-dependent constructions (grids from quantiles, Pareto orders) must be computed on a
split *disjoint* from the one used to certify the guarantee. :mod:`.api` enforces this.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def quantile_grid(scores: npt.ArrayLike, size: int) -> FloatArray:
    """Per-stage threshold grid of ``size`` points: ``-inf``, interior quantiles, ``+inf``.

    Args:
        scores: ``(n, S)`` scores (from a selection split).
        size: points per stage (≥ 3).

    Returns:
        ``(size, S)`` ascending in each column; row 0 = always answer, last row = always
        escalate.
    """
    if size < 3:
        raise ValueError("grid size must be >= 3")
    s = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    levels = np.linspace(0.0, 1.0, size)[1:-1]
    interior = np.quantile(s, levels, axis=0)  # (size-2, S)
    interior = np.maximum.accumulate(interior, axis=0)  # enforce monotone (ties)
    lo = np.full((1, s.shape[1]), -np.inf)
    hi = np.full((1, s.shape[1]), np.inf)
    return np.vstack([lo, interior, hi])


def fixed_grid(lo: float, hi: float, size: int, num_thresholds: int) -> FloatArray:
    """Data-independent grid: ``-inf``, ``linspace(lo, hi)``, ``+inf`` for each stage."""
    if size < 3:
        raise ValueError("grid size must be >= 3")
    col = np.concatenate([[-np.inf], np.linspace(lo, hi, size - 2), [np.inf]])
    return np.repeat(col[:, None], num_thresholds, axis=1)


def product_configs(grid: FloatArray) -> FloatArray:
    """All combinations of per-stage grid points: ``(G**S, S)``."""
    cols = [np.unique(grid[:, j]) for j in range(grid.shape[1])]
    return np.array(list(itertools.product(*cols)), dtype=np.float64).reshape(-1, grid.shape[1])


def diagonal_path(grid: FloatArray, offsets: Sequence[int]) -> FloatArray:
    """A monotone 1-D path through the grid, ordered least → most conservative.

    Step ``t`` uses grid index ``clip(t - o_k, 0, G-1)`` for stage ``k``. Every coordinate is
    non-decreasing in ``t``, and the final point is all ``+inf`` (always escalate).
    """
    g, s = grid.shape
    o = np.asarray(offsets, dtype=np.int64)
    if o.shape != (s,) or np.any(o < 0):
        raise ValueError(f"offsets must be {s} non-negative ints")
    steps = g + int(o.max())
    t = np.arange(steps)[:, None]
    idx = np.clip(t - o[None, :], 0, g - 1)
    return np.take_along_axis(grid, idx, axis=0)


def default_paths(grid: FloatArray, num_offsets: int = 3) -> list[FloatArray]:
    """Family of diagonal paths with per-stage offsets in ``{0, G/(2·num_offsets), …}``.

    Varying the offsets trades escalation between stages (e.g. answer more at stage 0 and
    less at stage 1). The energy-minimizing path is selected on a separate split.
    """
    g, s = grid.shape
    step = max(1, g // (2 * num_offsets))
    choices = [i * step for i in range(num_offsets)]
    paths = []
    for offs in itertools.product(choices, repeat=s):
        if min(offs) == 0:  # paths differing only by a global shift are redundant
            paths.append(diagonal_path(grid, offs))
    return paths


def pareto_order(risk: npt.ArrayLike, cost: npt.ArrayLike) -> IntArray:
    """Indices of the (risk, cost) Pareto front, ordered by increasing risk (decreasing cost).

    Used as the fixed-sequence testing order: the safest (most expensive) configurations are
    tested first, and testing walks toward cheaper, riskier ones until a null is not rejected.
    """
    r = np.asarray(risk, dtype=np.float64)
    c = np.asarray(cost, dtype=np.float64)
    order = np.lexsort((c, r))  # ascending risk; ties: lowest cost first (others dominated)
    front: list[int] = []
    best_cost = np.inf
    for j in order:
        if c[j] < best_cost:
            front.append(int(j))
            best_cost = c[j]
    return np.asarray(front, dtype=np.int64)
