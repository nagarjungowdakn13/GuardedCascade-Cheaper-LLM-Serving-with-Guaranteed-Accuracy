"""Weighted conformal risk control for covariate shift.

**Setting.** Calibration queries come from ``P``, test queries from ``Q``, and the shift is
in the covariates only: ``Q(y | x) = P(y | x)``. With the likelihood ratio
``w(x) = dQ/dP(x)`` known, weighted exchangeability (Tibshirani et al. 2019; the CRC paper,
Angelopoulos et al. 2024, Sec. 4) gives a per-test-point threshold:

    t̂(x) = min { t : (Σ_i w(X_i) L̃_i(t) + w(x)·B) / (Σ_i w(X_i) + w(x)) ≤ α }

with ``E_Q[L(λ(t̂(X)))] ≤ α``. The guarantee is exact when ``w`` is the true ratio. In
practice ``w`` is *estimated* with a probabilistic domain classifier trained on labelled
calibration covariates vs. unlabelled test covariates. It is also clipped for stability, so
the guarantee becomes approximate, degrading with the estimation error. Experiment (c)
measures how well it holds in practice.

The covariates must be available before routing decisions. We use stage-0 features, which
every query computes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from guardedcascade._logistic import fit_logistic, standardize
from guardedcascade.calibration.cascade import CascadeData, evaluate
from guardedcascade.calibration.crc import monotonize

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class DensityRatio:
    """``w(x) = (n_P / n_Q) · c(x) / (1 - c(x))`` from a logistic domain classifier ``c``."""

    mean: FloatArray
    scale: FloatArray
    coef: FloatArray
    bias: float
    prior_ratio: float
    clip: tuple[float, float]

    def __call__(self, x: npt.ArrayLike) -> FloatArray:
        z = (_as_features(x) - self.mean) / self.scale
        logit = np.clip(z @ self.coef + self.bias, -30, 30)
        w = self.prior_ratio * np.exp(logit)
        return np.asarray(np.clip(w, *self.clip), dtype=np.float64)


def _as_features(x: npt.ArrayLike) -> FloatArray:
    """1-D input = one feature per sample; 2-D input = (samples, features)."""
    a = np.asarray(x, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def fit_density_ratio(
    x_source: npt.ArrayLike,
    x_target: npt.ArrayLike,
    *,
    l2: float = 1.0,
    clip: tuple[float, float] = (0.05, 20.0),
    iters: int = 100,
) -> DensityRatio:
    """Estimate ``dQ/dP`` from samples of P (source) and Q (target) by logistic regression."""
    xs = _as_features(x_source)
    xt = _as_features(x_target)
    if xs.shape[1] != xt.shape[1]:
        raise ValueError("source and target must have the same number of features")
    x = np.vstack([xs, xt])
    y = np.concatenate([np.zeros(len(xs)), np.ones(len(xt))])
    mu, sd = standardize(x)
    coef, bias = fit_logistic((x - mu) / sd, y, l2=l2, iters=iters)
    return DensityRatio(
        mean=mu,
        scale=sd,
        coef=coef,
        bias=bias,
        prior_ratio=len(xs) / len(xt),
        clip=clip,
    )


def weighted_crc_indices(
    loss_path: FloatArray,
    w_cal: npt.ArrayLike,
    w_test: npt.ArrayLike,
    alpha: float,
    bound: float = 1.0,
) -> IntArray:
    """Per-test-point step along the path (``T-1`` = most conservative when infeasible)."""
    mono = monotonize(np.asarray(loss_path, dtype=np.float64))
    wc = np.asarray(w_cal, dtype=np.float64)
    wt = np.asarray(w_test, dtype=np.float64)
    s = wc @ mono  # (T,) weighted loss sums, non-increasing in t
    total = wc.sum()
    # Condition per test point j: s[t] <= alpha * (total + wt_j) - wt_j * bound.
    rhs = alpha * (total + wt) - wt * bound
    # s is non-increasing: first t with s[t] <= rhs via searchsorted on -s (non-decreasing).
    idx = np.searchsorted(-s, -rhs, side="left")
    return np.asarray(np.minimum(idx, mono.shape[1] - 1), dtype=np.int64)


def evaluate_weighted(
    cal: CascadeData,
    test: CascadeData,
    path: FloatArray,
    w_cal: npt.ArrayLike,
    w_test: npt.ArrayLike,
    alpha: float,
) -> tuple[FloatArray, FloatArray]:
    """Per-test-query (loss, cost) when each query uses its own weighted-CRC threshold."""
    loss_c, _ = evaluate(cal, path)
    idx = weighted_crc_indices(loss_c, w_cal, w_test, alpha, cal.bound)
    loss_t, cost_t = evaluate(test, path)  # (n_test, T)
    rows = np.arange(test.n)
    return loss_t[rows, idx], cost_t[rows, idx]
