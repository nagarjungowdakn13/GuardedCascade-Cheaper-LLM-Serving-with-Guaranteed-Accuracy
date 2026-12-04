"""Weighted CRC under synthetic covariate shift with a known likelihood ratio.

Calibration difficulty d ~ U(0, 1); test difficulty d ~ Beta(6, 5), which concentrates queries
near the small model's decision boundary where its confidence is least reliable. The true
ratio is w(d) = Beta(6, 5) pdf. Standard CRC must break (mean risk > α); weighted CRC with
the true ratio must hold (mean risk ≤ α + MC tolerance).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from guardedcascade.calibration.cascade import evaluate
from guardedcascade.calibration.crc import crc_calibrate_path, crc_index
from guardedcascade.calibration.grid import diagonal_path, quantile_grid
from guardedcascade.calibration.synthetic import SyntheticCascade
from guardedcascade.calibration.weighted import (
    evaluate_weighted,
    fit_density_ratio,
    weighted_crc_indices,
)

GEN = SyntheticCascade(qualities=(0.5, 0.9), costs=(1.0, 10.0))
ALPHA = 0.05


def test_weighted_indices_reduce_to_crc_with_unit_weights() -> None:
    rng = np.random.default_rng(0)
    loss = (rng.random((200, 30)) < np.linspace(0.3, 0.0, 30)).astype(float)
    loss[:, -1] = 0
    idx = weighted_crc_indices(loss, np.ones(200), np.ones(5), 0.1)
    assert np.all(idx == crc_index(loss, 0.1, 1.0)[0])


def test_heavier_test_weight_is_more_conservative() -> None:
    rng = np.random.default_rng(1)
    loss = (rng.random((300, 40)) < np.linspace(0.4, 0.0, 40)).astype(float)
    idx = weighted_crc_indices(loss, np.ones(300), np.array([0.1, 1.0, 10.0]), 0.1)
    assert idx[0] <= idx[1] <= idx[2]


def test_density_ratio_recovers_shift_direction() -> None:
    rng = np.random.default_rng(2)
    src = rng.random(5000)
    tgt = rng.beta(2, 1, 5000)
    w = fit_density_ratio(src, tgt)
    lo, hi = w(np.array([0.1, 0.9]))
    assert lo < 1.0 < hi


@pytest.mark.slow
def test_weighted_crc_restores_guarantee_under_shift() -> None:
    trials, n, n_test = 200, 800, 4000
    plain, weighted = np.empty(trials), np.empty(trials)
    for t in range(trials):
        rng = np.random.default_rng(t)
        d_cal = rng.random(n)
        cal, _ = GEN.sample_given_difficulty(d_cal, rng)
        d_test = rng.beta(6, 5, n_test)
        test, _ = GEN.sample_given_difficulty(d_test, rng)
        grid = quantile_grid(cal.scores, 25)
        path = diagonal_path(grid, [0])
        res = crc_calibrate_path(cal, path, ALPHA)
        plain[t] = evaluate(test, res.thresholds)[0].mean()
        loss_w, _ = evaluate_weighted(
            cal, test, path, stats.beta.pdf(d_cal, 6, 5), stats.beta.pdf(d_test, 6, 5), ALPHA
        )
        weighted[t] = loss_w.mean()
    tol = 3 * weighted.std(ddof=1) / np.sqrt(trials)
    assert plain.mean() > ALPHA, "shift should break unweighted CRC (else test has no power)"
    assert weighted.mean() <= ALPHA + tol, (weighted.mean(), ALPHA)
