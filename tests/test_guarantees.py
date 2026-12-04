"""Empirical verification of the statistical guarantees on synthetic data.

For a known data-generating process we repeat calibration over many independent calibration
draws and measure each chosen configuration's *true* risk on a very large independent test
sample.

* CRC promises ``E[risk] ≤ α``, so the mean true risk over trials must be ≤ α (+ MC error).
* LTT promises ``P(risk > α) ≤ δ``, so the violation frequency must be ≤ δ (+ MC error).

A negative control (naive calibration without finite-sample correction) must visibly
*violate* the target; this shows the test has power to detect a broken calibrator.
"""

from __future__ import annotations

import numpy as np
import pytest

from guardedcascade.calibration import CalibrationSettings, CascadeData, RiskTarget, calibrate
from guardedcascade.calibration.cascade import evaluate
from guardedcascade.calibration.grid import product_configs, quantile_grid
from guardedcascade.calibration.synthetic import SyntheticCascade

TEST_N = 200_000
SCENARIOS = {
    "3-stage": SyntheticCascade(),
    "2-stage": SyntheticCascade(qualities=(0.55, 0.85), costs=(1.0, 10.0)),
}


@pytest.fixture(scope="module")
def test_sets() -> dict[str, CascadeData]:
    return {k: g.sample(TEST_N, np.random.default_rng(10_000)) for k, g in SCENARIOS.items()}


def true_risk(test: CascadeData, thresholds: tuple[float, ...]) -> float:
    loss, _ = evaluate(test, np.asarray(thresholds))
    return float(loss.mean())


def _mc_tol(values: np.ndarray) -> float:
    # 3 standard errors of the trial mean + 3 s.e. of the test-set risk estimate.
    se_trials = values.std(ddof=1) / np.sqrt(values.size)
    se_test = np.sqrt(max(values.mean(), 1e-4) / TEST_N)
    return float(3 * se_trials + 3 * se_test)


@pytest.mark.slow
@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("alpha", [0.02, 0.05, 0.1])
def test_crc_expected_risk_controlled(
    scenario: str, alpha: float, test_sets: dict[str, CascadeData]
) -> None:
    gen, test = SCENARIOS[scenario], test_sets[scenario]
    trials, n = 300, 600
    risks = np.empty(trials)
    for t in range(trials):
        data = gen.sample(n, np.random.default_rng(t))
        prof = calibrate(data, RiskTarget(alpha=alpha), settings=CalibrationSettings(seed=t))
        risks[t] = true_risk(test, prof.thresholds)
    assert risks.mean() <= alpha + _mc_tol(risks), (risks.mean(), alpha)


@pytest.mark.slow
@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize(("alpha", "delta"), [(0.02, 0.1), (0.05, 0.05), (0.1, 0.2)])
@pytest.mark.parametrize("fwer", ["fixed_sequence", "bonferroni"])
def test_ltt_high_probability_controlled(
    scenario: str, alpha: float, delta: float, fwer: str, test_sets: dict[str, CascadeData]
) -> None:
    gen, test = SCENARIOS[scenario], test_sets[scenario]
    trials, n = 300, 1000
    violations = 0
    for t in range(trials):
        data = gen.sample(n, np.random.default_rng(t))
        prof = calibrate(
            data,
            RiskTarget(alpha=alpha, delta=delta),
            settings=CalibrationSettings(seed=t, fwer=fwer, grid_size=15),
        )
        violations += true_risk(test, prof.thresholds) > alpha
    rate = violations / trials
    assert rate <= delta + 3 * np.sqrt(delta * (1 - delta) / trials), (rate, delta)


def test_naive_calibration_violates(test_sets: dict[str, CascadeData]) -> None:
    """Negative control: picking the cheapest config with empirical risk ≤ α is NOT valid."""
    gen, test = SCENARIOS["3-stage"], test_sets["3-stage"]
    alpha, trials, n = 0.05, 100, 300
    violations = 0
    for t in range(trials):
        data = gen.sample(n, np.random.default_rng(t))
        configs = product_configs(quantile_grid(data.scores, 15))
        loss, cost = evaluate(data, configs)
        ok = np.flatnonzero(loss.mean(axis=0) <= alpha)
        best = ok[np.argmin(cost.mean(axis=0)[ok])]
        violations += true_risk(test, tuple(configs[best])) > alpha
    # Typically ~50-90% violations; anything near a valid delta would mean no test power.
    assert violations / trials > 0.3
