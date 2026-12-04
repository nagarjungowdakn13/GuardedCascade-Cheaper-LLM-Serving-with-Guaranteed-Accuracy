"""Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei; 2021).

**Guarantee (high probability / PAC).** Assume the calibration losses are i.i.d. (for a fixed
configuration λ, the n losses ``L_i(λ)`` are i.i.d. draws from the test distribution). For
every configuration λ in a finite set Λ, test ``H_λ: R(λ) > α`` with a valid p-value, and
apply an FWER-controlling procedure at level δ. Then, with probability ≥ 1 - δ over the
calibration set, *every* rejected λ satisfies ``R(λ) ≤ α``, where ``R(λ) = E[L(λ)]`` on the
test distribution. Any choice among the rejected set, such as the cheapest, inherits the
guarantee. No monotonicity is needed.

If nothing is rejected we fall back to always-largest. For the vs-largest 0/1 loss that
configuration has risk exactly 0, so the guarantee still holds trivially.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.cascade import CascadeData, always_largest, evaluate
from guardedcascade.calibration.fwer import bonferroni, fixed_sequence
from guardedcascade.calibration.pvalues import PValueMethod, pvalues

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
FWERMethod = Literal["bonferroni", "fixed_sequence"]


@dataclass(frozen=True)
class LTTResult:
    thresholds: FloatArray
    feasible: bool  # False => fell back to always-largest
    emp_risk: float
    emp_cost: float
    num_tested: int
    num_rejected: int
    p_values: FloatArray = field(repr=False)
    rejected: BoolArray = field(repr=False)


def ltt_calibrate(
    data: CascadeData,
    configs: FloatArray,
    alpha: float,
    delta: float,
    *,
    pvalue: PValueMethod = "hb",
    fwer: FWERMethod = "bonferroni",
    order: npt.ArrayLike | None = None,
) -> LTTResult:
    """Certify configurations with LTT and return the cheapest certified one.

    Args:
        configs: ``(m, K-1)`` candidate thresholds (fixed before seeing ``data``).
        order: required for ``fixed_sequence``; must not depend on ``data``.
    """
    if not 0.0 < alpha < data.bound:
        raise ValueError("alpha must be in (0, bound)")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    configs = np.atleast_2d(np.asarray(configs, dtype=np.float64))
    loss, cost = evaluate(data, configs)
    scaled = loss / data.bound
    if pvalue == "binomial" and not np.isin(scaled, (0.0, 1.0)).all():
        raise ValueError("binomial p-values require {0, B} losses; use 'hb'")
    rhat = scaled.mean(axis=0)
    p = pvalues(rhat, data.n, alpha / data.bound, pvalue)

    if fwer == "bonferroni":
        rej = bonferroni(p, delta)
    elif fwer == "fixed_sequence":
        if order is None:
            raise ValueError("fixed_sequence requires a data-independent order")
        rej = fixed_sequence(p, delta, order)
    else:
        raise ValueError(f"unknown FWER method {fwer!r}")

    mean_cost = cost.mean(axis=0)
    if rej.any():
        cand = np.flatnonzero(rej)
        best = int(cand[np.argmin(mean_cost[cand])])
        return LTTResult(
            thresholds=configs[best],
            feasible=True,
            emp_risk=float(loss[:, best].mean()),
            emp_cost=float(mean_cost[best]),
            num_tested=int(configs.shape[0]),
            num_rejected=int(rej.sum()),
            p_values=p,
            rejected=rej,
        )

    safe = always_largest(data.num_stages)
    l_safe, c_safe = evaluate(data, safe)
    return LTTResult(
        thresholds=safe,
        feasible=False,
        emp_risk=float(l_safe.mean()),
        emp_cost=float(c_safe.mean()),
        num_tested=int(configs.shape[0]),
        num_rejected=0,
        p_values=p,
        rejected=rej,
    )
