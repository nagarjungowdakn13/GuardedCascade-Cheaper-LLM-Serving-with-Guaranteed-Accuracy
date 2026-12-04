from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from guardedcascade.calibration import (
    CalibrationProfile,
    CalibrationSettings,
    CascadeData,
    RiskTarget,
    calibrate,
    evaluate,
    final_stage,
    vs_largest_loss,
)
from guardedcascade.calibration.crc import crc_index, monotonize
from guardedcascade.calibration.fwer import bonferroni, fixed_sequence
from guardedcascade.calibration.grid import diagonal_path, pareto_order, quantile_grid
from guardedcascade.calibration.pvalues import binomial, hoeffding, hoeffding_bentkus
from guardedcascade.calibration.synthetic import SyntheticCascade

finite = st.floats(-5, 5, allow_nan=False)


@settings(max_examples=100, deadline=None)
@given(
    arrays(np.float64, st.tuples(st.integers(1, 20), st.just(2)), elements=finite),
    arrays(np.float64, st.tuples(st.integers(1, 5), st.just(2)), elements=finite),
)
def test_final_stage_matches_naive(scores: np.ndarray, configs: np.ndarray) -> None:
    got = final_stage(scores, configs)
    for i in range(scores.shape[0]):
        for j in range(configs.shape[0]):
            k = next((k for k in range(2) if scores[i, k] >= configs[j, k]), 2)
            assert got[i, j] == k


def test_vs_largest_loss_truth_table() -> None:
    c = np.array([[1, 1], [0, 1], [1, 0], [0, 0]], dtype=bool)
    np.testing.assert_array_equal(vs_largest_loss(c), [[0, 0], [1, 0], [0, 0], [0, 0]])


def test_evaluate_costs_are_cumulative() -> None:
    data = CascadeData.from_arrays([[0.9], [0.1]], [[0, 0], [1, 0]], [[1, 10], [1, 10]])
    loss, cost = evaluate(data, [[0.5]])
    np.testing.assert_array_equal(loss[:, 0], [0, 0])
    np.testing.assert_array_equal(cost[:, 0], [1, 11])


def test_cascade_data_validation() -> None:
    with pytest.raises(ValueError, match="losses"):
        CascadeData.from_arrays([[0.5]], [[2.0, 0.0]], [[1, 1]])
    with pytest.raises(ValueError, match="scores"):
        CascadeData.from_arrays([[0.5, 0.5]], [[0.0, 0.0]], [[1, 1]])


@pytest.mark.parametrize("fn", [hoeffding, binomial, hoeffding_bentkus])
def test_pvalues_superuniform_binary(fn: object) -> None:
    rng = np.random.default_rng(0)
    n, alpha, reps = 200, 0.1, 20_000
    rhat = rng.binomial(n, alpha, reps) / n  # null boundary: true risk == alpha
    p = fn(rhat, n, alpha)  # type: ignore[operator]
    for u in (0.01, 0.05, 0.1, 0.2):
        tol = 3 * np.sqrt(u * (1 - u) / reps)
        assert (p <= u).mean() <= u + tol


@pytest.mark.parametrize("fn", [hoeffding, hoeffding_bentkus])
def test_pvalues_superuniform_bounded(fn: object) -> None:
    rng = np.random.default_rng(1)
    n, alpha, reps = 100, 0.2, 20_000
    a = 2.0  # Beta(a, b) with mean alpha
    b = a * (1 - alpha) / alpha
    rhat = rng.beta(a, b, (reps, n)).mean(axis=1)
    p = fn(rhat, n, alpha)  # type: ignore[operator]
    for u in (0.01, 0.05, 0.1):
        assert (p <= u).mean() <= u + 3 * np.sqrt(u * (1 - u) / reps)


@pytest.mark.parametrize("fn", [hoeffding, binomial, hoeffding_bentkus])
def test_pvalues_monotone(fn: object) -> None:
    r = np.linspace(0, 1, 201)
    p = fn(r, 200, 0.1)  # type: ignore[operator]
    assert np.all(np.diff(p) >= -1e-12)
    assert np.all((p >= 0) & (p <= 1))


def test_fwer_procedures() -> None:
    p = np.array([0.001, 0.2, 0.004, 0.03])
    np.testing.assert_array_equal(bonferroni(p, 0.05), [True, False, True, False])
    np.testing.assert_array_equal(fixed_sequence(p, 0.05, [0, 2, 3, 1]), [1, 0, 1, 1])
    np.testing.assert_array_equal(fixed_sequence(p, 0.05, [1, 0, 2, 3]), [0, 0, 0, 0])


def test_monotonize_and_crc_index() -> None:
    loss = np.array([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=float)
    mono = monotonize(loss)
    np.testing.assert_array_equal(mono, [[1, 1, 1, 0], [1, 1, 0, 0]])
    assert np.all(np.diff(mono, axis=1) <= 0)
    # n=2: B/(n+1) = 1/3 > alpha=0.1 -> infeasible, falls back to last index.
    idx, ok, _ = crc_index(loss, 0.1, 1.0)
    assert (idx, ok) == (3, False)


def test_diagonal_path_monotone_and_ends_safe() -> None:
    grid = quantile_grid(np.random.default_rng(0).random((100, 2)), 10)
    path = diagonal_path(grid, [0, 3])
    assert np.all(path[1:] >= path[:-1])
    assert np.all(np.isposinf(path[-1]))
    assert np.all(np.isneginf(path[0, :1]))


def test_pareto_order() -> None:
    risk = np.array([0.0, 0.1, 0.05, 0.2, 0.1])
    cost = np.array([10.0, 2.0, 5.0, 1.0, 3.0])
    # (0.0,10) -> (0.05,5) -> (0.1,2) -> (0.2,1); (0.1,3) is dominated.
    np.testing.assert_array_equal(pareto_order(risk, cost), [0, 2, 1, 3])


@pytest.mark.parametrize("delta", [None, 0.1])
def test_calibrate_profile_roundtrip(delta: float | None) -> None:
    data = SyntheticCascade().sample(800, np.random.default_rng(0))
    prof = calibrate(data, RiskTarget(alpha=0.1, delta=delta), stage_names=("s", "m", "l"))
    again = CalibrationProfile.model_validate_json(prof.model_dump_json())
    assert again == prof
    assert prof.method == ("crc" if delta is None else "ltt")
    assert prof.n_selection + prof.n_certification == 800


def test_calibrate_saves_energy_when_target_is_loose() -> None:
    data = SyntheticCascade().sample(3000, np.random.default_rng(0))
    largest_cost = float(np.cumsum(data.stage_cost, axis=1)[:, -1].mean())
    for delta in (None, 0.1):
        prof = calibrate(data, RiskTarget(alpha=0.1, delta=delta))
        assert prof.feasible
        assert prof.emp_cost_cert < 0.8 * largest_cost


def test_ltt_falls_back_to_largest_when_infeasible() -> None:
    data = SyntheticCascade().sample(50, np.random.default_rng(0))
    prof = calibrate(data, RiskTarget(alpha=0.001, delta=0.05))
    assert not prof.feasible
    assert all(np.isinf(t) and t > 0 for t in prof.thresholds)
    assert prof.emp_risk_cert == 0.0


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="max_configs"):
        calibrate(
            SyntheticCascade().sample(100, np.random.default_rng(0)),
            RiskTarget(alpha=0.1, delta=0.1),
            settings=CalibrationSettings(grid_size=50, max_configs=10),
        )
