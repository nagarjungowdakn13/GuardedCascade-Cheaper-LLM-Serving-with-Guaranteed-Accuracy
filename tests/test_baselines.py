"""Baselines: correctness, and that nothing is fit on the test split."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from guardedcascade.calibration.cascade import CascadeData
from guardedcascade.calibration.grid import product_configs, quantile_grid
from guardedcascade.evaluation import baselines as bl


def two_stage(
    n: int, seed: int, cost_scale: float = 1.0
) -> tuple[CascadeData, npt.NDArray[np.bool_]]:
    """Small model right iff its score > 0.5 (perfect scorer); large model always right."""
    rng = np.random.default_rng(seed)
    s = rng.random((n, 1))
    correct = np.column_stack([s[:, 0] > 0.5, np.ones(n, dtype=bool)])
    loss = np.column_stack([(~correct[:, 0]).astype(float), np.zeros(n)])
    cost = np.column_stack([np.full(n, 1.0), np.full(n, 9.0)]) * cost_scale
    return CascadeData(scores=s, stage_loss=loss, stage_cost=cost), correct


def test_fixed_baselines() -> None:
    d, c = two_stage(400, 0)
    small = bl.always_smallest(d, c).summary()
    large = bl.always_largest(d, c).summary()
    assert large["accuracy"] == 1.0
    assert large["risk"] == 0.0
    assert small["cost"] == 1.0
    assert large["cost"] == 10.0  # cascade cost is cumulative: both stages run
    assert abs(float(small["accuracy"]) - 0.5) < 0.1  # type: ignore[arg-type]
    # A perfect scorer at tau = 0.5 recovers full accuracy at intermediate cost.
    unc = bl.uncalibrated_threshold(d, c, 0.5).summary()
    assert unc["accuracy"] == 1.0


def test_random_routing_uses_calibration_costs_only() -> None:
    cal, _ = two_stage(500, 1)
    test, ct = two_stage(500, 2, cost_scale=100.0)  # test costs wildly different
    res = bl.random_routing(cal, test, ct, target_cost=5.0, rng=np.random.default_rng(0))
    # p = (5 - 1) / (9 - 1) from calibration costs; test costs must not influence it.
    assert res.meta["p_large"] == 0.5


def test_frugal_respects_budget_on_calibration() -> None:
    cal, cc = two_stage(600, 3)
    test, ct = two_stage(600, 4)
    configs = product_configs(quantile_grid(cal.scores, 15))
    tight = bl.frugal_cascade(cal, cc, test, ct, configs, budget=1.0).summary()
    loose = bl.frugal_cascade(cal, cc, test, ct, configs, budget=10.0).summary()
    assert float(tight["cost"]) <= float(loose["cost"])  # type: ignore[arg-type]
    assert float(loose["accuracy"]) >= 0.95  # type: ignore[arg-type]


def test_prompt_router_learns_from_prompt_text() -> None:
    rng = np.random.default_rng(5)
    n = 600
    hard = rng.random(n) < 0.5
    prompts = [("prove the theorem rigorously" if h else "add two numbers") + f" #{i}"
               for i, h in enumerate(hard)]  # fmt: skip
    s = rng.random((n, 1))
    loss = np.column_stack([hard.astype(float), np.zeros(n)])
    cost = np.column_stack([np.ones(n), np.full(n, 9.0)])
    data = CascadeData(scores=s, stage_loss=loss, stage_cost=cost)
    correct = np.column_stack([~hard, np.ones(n, dtype=bool)])
    fit, tune, test = (data.subset(np.arange(a, a + 200)) for a in (0, 200, 400))
    res = bl.prompt_router(
        fit, prompts[:200], tune, prompts[200:400], test, prompts[400:], correct[400:], 5.0
    ).summary()
    # Hard prompts go to the large model; cost lands near the target on held-out queries.
    assert float(res["accuracy"]) > 0.9  # type: ignore[arg-type]
    assert abs(float(res["cost"]) - 5.0) < 1.0  # type: ignore[arg-type]


def test_hashed_features_are_stable() -> None:
    a = bl.hashed_features(["Hello world", "hello  WORLD"])
    assert np.allclose(a[0], a[1])
    assert a.shape == (2, 513)
