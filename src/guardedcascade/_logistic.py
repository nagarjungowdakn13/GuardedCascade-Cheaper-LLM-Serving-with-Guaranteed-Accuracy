"""Small dependency-free L2-regularized logistic regression (Newton / IRLS)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def sigmoid(z: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), dtype=np.float64)


def standardize(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return mu, sd


def fit_logistic(
    z: FloatArray, y: npt.ArrayLike, l2: float = 1.0, iters: int = 100
) -> tuple[FloatArray, float]:
    """Fit ``P(y=1|z) = σ(z·w + b)``; ``z`` should be standardized. Bias is unpenalized."""
    yy = np.asarray(y, dtype=np.float64)
    if z.shape[0] != yy.shape[0] or z.shape[0] == 0:
        raise ValueError("features and labels must be non-empty and aligned")
    za = np.hstack([z, np.ones((z.shape[0], 1))])
    w = np.zeros(za.shape[1])
    reg = l2 * np.eye(za.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = sigmoid(za @ w)
        grad = za.T @ (p - yy) + reg @ w
        hess = (za * (p * (1 - p))[:, None]).T @ za + reg + 1e-9 * np.eye(za.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w[:-1], float(w[-1])
