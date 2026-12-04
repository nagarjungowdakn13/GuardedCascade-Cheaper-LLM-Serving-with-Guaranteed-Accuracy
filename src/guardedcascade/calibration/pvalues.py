"""Valid p-values for the null ``H_λ: R(λ) > α`` from i.i.d. bounded losses.

Each function receives the empirical risk ``r̂`` of ``n`` i.i.d. losses in ``[0, 1]``. It
returns a p-value that is super-uniform under the null: ``P(p ≤ u) ≤ u`` for every
``u ∈ [0, 1]`` whenever the true risk is ``≥ α``. Smaller is stronger evidence that the risk
is below α. References: Angelopoulos, Bates, Candès, Jordan, Lei, *Learn then Test* (2021),
Sec. 3; Bates et al., *Distribution-free, risk-controlling prediction sets* (2021).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

FloatArray = npt.NDArray[np.float64]
PValueMethod = Literal["hoeffding", "binomial", "hb"]


def _check(n: int, alpha: float) -> None:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")


def hoeffding(rhat: npt.ArrayLike, n: int, alpha: float) -> FloatArray:
    """Hoeffding: ``p = exp(-2n (α - r̂)_+^2)``. Valid for any losses in [0, 1]."""
    _check(n, alpha)
    r = np.asarray(rhat, dtype=np.float64)
    gap = np.clip(alpha - r, 0.0, None)
    return np.asarray(np.exp(-2.0 * n * gap**2), dtype=np.float64)


def binomial(rhat: npt.ArrayLike, n: int, alpha: float) -> FloatArray:
    """Exact binomial tail ``p = P(Bin(n, α) ≤ n r̂)``. Valid only for {0, 1} losses.

    It is exact for binary losses because ``n r̂ ~ Bin(n, R)``, which is stochastically
    larger than ``Bin(n, α)`` when ``R ≥ α``.
    """
    _check(n, alpha)
    k = np.rint(np.asarray(rhat, dtype=np.float64) * n)
    return np.asarray(stats.binom.cdf(k, n, alpha), dtype=np.float64)


def _h1(a: FloatArray, b: float) -> FloatArray:
    # KL divergence between Bernoulli(a) and Bernoulli(b), with 0 log 0 = 0.
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(a > 0, a * np.log(a / b), 0.0)
        t2 = np.where(a < 1, (1 - a) * np.log((1 - a) / (1 - b)), 0.0)
    return np.asarray(t1 + t2, dtype=np.float64)


def hoeffding_bentkus(rhat: npt.ArrayLike, n: int, alpha: float) -> FloatArray:
    """Hoeffding–Bentkus: ``min(exp(-n h1(r̂∧α, α)), e·P(Bin(n, α) ≤ ⌈n r̂⌉))``.

    Valid for any losses in [0, 1] (Bates et al. 2021, Prop. 3) and usually the
    tightest of the three.
    """
    _check(n, alpha)
    r = np.asarray(rhat, dtype=np.float64)
    hoeff = np.exp(-n * _h1(np.minimum(r, alpha), alpha))
    bentkus = np.e * stats.binom.cdf(np.ceil(n * r - 1e-9), n, alpha)
    return np.asarray(np.minimum(np.minimum(hoeff, bentkus), 1.0), dtype=np.float64)


def pvalues(rhat: npt.ArrayLike, n: int, alpha: float, method: PValueMethod = "hb") -> FloatArray:
    if method == "hoeffding":
        return hoeffding(rhat, n, alpha)
    if method == "binomial":
        return binomial(rhat, n, alpha)
    if method == "hb":
        return hoeffding_bentkus(rhat, n, alpha)
    raise ValueError(f"unknown p-value method {method!r}")
