"""Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster; ICLR 2024).

**Guarantee (expected loss / marginal).** Let ``L_1..L_{n+1}`` be exchangeable random
functions ``L_i: T → [0, B]`` on an ordered index set ``T``. Each is non-increasing in the
index ``t``, with ``L_i(t_max) ≤ α``. Define

    t̂ = min { t : n/(n+1) · R̂_n(t) + B/(n+1) ≤ α }.

Then ``E[L_{n+1}(t̂)] ≤ α``, where the expectation is over the calibration set *and* the
test point.

**Cascades are not monotone.** Raising one stage's threshold can route a query to a later
stage that is wrong where the earlier one was right. We therefore calibrate along a 1-D path
``t ↦ λ(t)`` in threshold space and replace each per-query loss by its *monotonization*
``L̃_i(t) = max_{t' ≥ t} L_i(λ(t'))``. ``L̃_i`` is non-increasing and ``L̃_i ≥ L_i``, so
``E[L_{n+1}(λ(t̂))] ≤ E[L̃_{n+1}(t̂)] ≤ α``. The path must not depend on the calibration
data (use a disjoint split to choose it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.cascade import CascadeData, evaluate

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CRCPathResult:
    index: int  # chosen step along the path
    thresholds: FloatArray
    feasible: bool  # False if even the most conservative step fails the CRC inequality
    adjusted_risk: float  # n/(n+1) R̃(t̂) + B/(n+1), the certified bound's left-hand side
    emp_risk: float  # plain empirical risk R̂(λ(t̂)) (non-monotonized)
    emp_cost: float


def monotonize(loss_path: FloatArray) -> FloatArray:
    """Per-row running max from the right: ``out[i, t] = max_{t' ≥ t} loss[i, t']``."""
    return np.maximum.accumulate(loss_path[:, ::-1], axis=1)[:, ::-1]


def crc_index(loss_path: FloatArray, alpha: float, bound: float) -> tuple[int, bool, float]:
    """CRC on a precomputed ``(n, T)`` loss matrix ordered least → most conservative."""
    n, t = loss_path.shape
    if n == 0:
        raise ValueError("empty calibration set")
    mono = monotonize(loss_path)
    adjusted = (n / (n + 1.0)) * mono.mean(axis=0) + bound / (n + 1.0)
    ok = adjusted <= alpha + 1e-12
    if not ok.any():
        return t - 1, False, float(adjusted[-1])
    idx = int(np.argmax(ok))  # adjusted is non-increasing, so ok is a suffix
    return idx, True, float(adjusted[idx])


def crc_calibrate_path(data: CascadeData, path: FloatArray, alpha: float) -> CRCPathResult:
    """Run CRC along ``path`` (``(T, K-1)`` thresholds, least → most conservative)."""
    if not 0.0 < alpha <= data.bound:
        raise ValueError("alpha must be in (0, bound]")
    loss, cost = evaluate(data, path)
    idx, feasible, adj = crc_index(loss, alpha, data.bound)
    return CRCPathResult(
        index=idx,
        thresholds=np.asarray(path[idx], dtype=np.float64),
        feasible=feasible,
        adjusted_risk=adj,
        emp_risk=float(loss[:, idx].mean()),
        emp_cost=float(cost[:, idx].mean()),
    )
